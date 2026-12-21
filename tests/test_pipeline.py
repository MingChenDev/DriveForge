import json
from pathlib import Path
import pytest,torch,yaml
from driveforge import datasets as d,evaluation as ev,world_model as wm,curation as cu,vlm
from driveforge.__main__ import experiment

c=yaml.safe_load(Path("configs/mini.yaml").read_bytes())|yaml.safe_load(Path("configs/synthetic.yaml").read_bytes())
frames=d.prepare(c,None)
box=dict(category="car",bbox=[0,0,10,10],confidence=.9)
key=lambda f:f["sample_data_token"]


def test_split():
    assert d.split(range(10),2)==d.split(reversed(range(10)),2)
    with pytest.raises(ValueError):
        d.validate(frames+[dict(frames[0],split="bad",sample_data_token="other",timestamp=-1)])


def test_projection():
    pose=dict(rotation=[1,0,0,0],translation=[0,0,0])
    cal=dict(pose,camera_intrinsic=[[90,0,50],[0,90,50],[0,0,1]])
    a=dict(pose,size=[2,2,2],translation=[0,0,10])
    assert d.project(a,pose,cal,55,100)==[40,40,55,60]
    a["translation"]=[0,0,-3]
    assert d.project(a,pose,cal,100,100) is None
    a["translation"]=[0,0,.5]
    assert d.project(a,pose,cal,100,100)==[0,0,100,100]


def test_mapping():
    assert d.category("vehicle.bus.rigid")=="bus"
    assert d.category("human.pedestrian.adult")=="pedestrian"
    assert d.category("animal") is None


def test_assignment():
    assert ev.iou([0,0,2,2],[1,0,3,2])==pytest.approx(1/3)
    b=dict(box,category="bus")
    assert ev.match([box,b],[b,box],.3)==[(0,1),(1,0)]


def test_lifecycle():
    fs=frames[:6]+frames[40:41]
    det={key(f):[box] if i in (0,2,5,6) else [] for i,f in enumerate(fs)}
    t=ev.track(fs[::-1],det,dict(c,misses=1))
    ids=[t[key(fs[i])][0]["track_id"] for i in (0,2,5,6)]
    assert ids[0]==ids[1] and len(set(ids))==3


def test_json():
    a=d.target([box])
    assert d.parse(json.dumps(a),["car"])==a
    assert d.parse(json.dumps(a),["bus"]) is None
    assert d.parse("invalid",[]) is None
    assert d.parse('{"objects_present":[],"object_counts":{"car":1}}',["car"]) is None
    with pytest.raises(ValueError):
        cu.Candidate.model_validate(box)


def test_metrics():
    fs=frames[:3]
    p={key(f):[dict(f["objects"][0],track_id="a",confidence=.9)] for f in fs}
    scores,_=ev.evaluate(fs,p,["car"])
    assert scores["idf1"]==scores["mAP"]==1
    p[key(fs[1])]=[]
    p[key(fs[2])][0]["track_id"]="b"
    scores,_=ev.evaluate(fs,p,["car"])
    assert scores["switches"]==scores["fragmentation"]==1
    ans={key(f):dict(parsed=None) for f in fs}
    assert ev.semantics(fs,ans,["car"])["exact"]==0


def test_windows():
    rows=wm.windows(frames,c,"held")
    assert rows.shape==(29,12)
    for row in rows:
        assert len({frames[i]["scene_token"] for i in row})==1
    with pytest.raises(ValueError):
        wm.windows(frames[:6]+frames[40:46],c,frames[0]["split"])


def test_backward():
    model=wm.Forecast(c)
    p=model(torch.randn(2,8,16))
    assert p.shape==(2,4,16)
    loss=torch.nn.functional.mse_loss(p,torch.zeros_like(p))
    assert torch.allclose(loss,p.square().mean())
    loss.backward()
    assert model.head.weight.grad.norm()>0


def test_ranking():
    fs=frames[:2]
    keys=list(map(key,fs))
    r=cu.rank(fs,{k:[] for k in keys},{k:dict(parsed=None) for k in keys},
              {k:dict(errors=[i]) for i,k in enumerate(keys)},c)
    assert r[0]["frame_id"]==keys[1]
    assert cu.audit(r,dict(zip(keys,[False,True])),.5)["selected"]["enrichment"]==2


def test_resume_report(tmp_path):
    cfg=dict(c,epochs=1)
    experiment("benchmark",cfg,tmp_path)
    experiment("train-world-model",cfg,tmp_path)
    assert len((tmp_path/"training_history.csv").read_text().splitlines())==3
    assert json.loads((tmp_path/"metrics.json").read_bytes())["synthetic"]
    assert "SYNTHETIC" in (tmp_path/"report.html").read_text()
    a=json.loads((tmp_path/"coco.json").read_bytes())["annotations"][0]
    assert a["bbox"][2:]==[30,30] and a["review_status"]=="unreviewed"


@pytest.mark.real
@pytest.mark.skipif(not Path("data/raw/v1.0-mini").exists(),reason="nuScenes missing")
def test_mini(tmp_path):
    assert d.prepare(dict(c,version="v1.0-mini"),tmp_path)


@pytest.mark.gpu
@pytest.mark.skipif(not Path("models/qwen/revision.txt").exists() or not torch.cuda.is_available(),reason="requires Qwen and CUDA")
def test_adapter(tmp_path):
    from PIL import Image
    path=tmp_path/"image.png"
    Image.new("RGB",(224,224)).save(path)
    cfg=dict(c,device="cuda",vlm_epochs=1,accumulate=1)
    fs=[dict(frames[0],image_path=str(path),split=s) for s in ("train","val")]
    result=vlm.fit(cfg,fs,tmp_path,lambda *args:None)
    assert result["steps"]==1 and result["trainable"]>0
