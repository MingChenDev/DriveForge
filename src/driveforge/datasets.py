import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from pydantic import BaseModel, PositiveInt, StrictInt, ConfigDict, model_validator


class Semantic(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    objects_present: list[str]
    object_counts: dict[str, PositiveInt]

    @model_validator(mode="after")
    def aligned(self):
        if sorted(self.objects_present) != sorted(self.object_counts):
            raise ValueError("counts disagree")
        return self


def parse(raw: str, classes: list) -> dict | None:
    try:
        s = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        obj = Semantic.model_validate_json(s)
        if set(obj.objects_present) <= set(classes):
            return obj.model_dump()
    except ValueError:
        pass
    return None


def target(objects):
    counts = Counter(o["category"] for o in objects)
    return dict(objects_present=sorted(counts), object_counts=dict(sorted(counts.items())))


def category(name):
    if name.startswith("human.pedestrian.") and name.split(".")[-1] in ("adult","child","construction_worker","police_officer"):
        return "pedestrian"
    if name.startswith("vehicle."):
        return name.split(".")[1]


def split(scenes, seed):
    names = sorted(set(scenes))
    if len(names) < 3:
        raise ValueError("need three scenes")
    random.Random(seed).shuffle(names)
    n = max(1, round(len(names)*.085))
    return {s: "held" if i<n else "val" if i<2*n else "train" for i,s in enumerate(names)}


def rotation(r):
    return Rotation.from_quat(np.roll(r["rotation"], -1)).as_matrix()


def project(a, pose, cal, w, h):
    width,length,height = a["size"]
    if min(a["size"]) <= 0:
        return
    p = (np.indices((2,2,2)).reshape(3,-1).T-.5)*[length,width,height]
    p = p @ rotation(a).T + a["translation"]
    for r in (pose,cal):
        p = (p-r["translation"]) @ rotation(r)
    points = list(p[p[:,2]>=.1])
    for i,u in enumerate(p):
        for bit in (1,2,4):
            v = p[i^bit]
            if u[2]<.1<=v[2]:
                points.append(u+(v-u)*((.1-u[2])/(v[2]-u[2])))
    if not points:
        return
    uv = np.array(points) @ np.array(cal["camera_intrinsic"]).T
    xy = (uv[:,:2]/uv[:,2:]).clip(0,[w,h])
    lo,hi = xy.min(0),xy.max(0)
    if np.all(hi-lo>=1):
        return [*lo.tolist(),*hi.tolist()]


def validate(frames):
    seen, ids, times = {}, set(), set()
    for f in frames:
        s,k = f["scene_token"],f["sample_data_token"]
        t = s,f["camera_id"],f["timestamp"]
        if seen.setdefault(s,f["split"]) != f["split"] or k in ids or t in times:
            raise ValueError("duplicate or scene leakage")
        ids.add(k)
        times.add(t)
        for o in f["objects"]:
            x,y,r,b = o["bbox"]
            if not (0<=x<r<=f["image_width"] and 0<=y<b<=f["image_height"]):
                raise ValueError("invalid box")
    if set(seen.values()) != {"train","val","held"}:
        raise ValueError("missing split")
    return sorted(frames,key=lambda f:(f["scene_token"],f["camera_id"],f["timestamp"]))


def prepare(c: dict, out: Path):
    frames = []
    if c["version"]=="synthetic":
        for scene,part in split(range(10),c["seed"]).items():
            for i in range(40):
                k = f"s{scene}-{i}"
                frames.append(dict(scene_token=str(scene),sample_token=k,sample_data_token=k,
                    camera_id="CAM_FRONT",timestamp=i*500000,image_width=160,image_height=90,
                    image_path=None,split=part,provenance="synthetic",
                    objects=[dict(category="car",bbox=[i,20,i+30,50],instance="a")]))
        return validate(frames)
    if c["version"] not in ("v1.0-mini","v1.0-trainval"):
        raise ValueError("labeled releases only")
    root = Path(c["root"]).resolve()
    def table(name):
        return json.loads((root/c["version"]/(name+".json")).read_bytes())
    def index(name):
        return {r["token"]:r for r in table(name)}
    samples,poses,cals,sensors,instances,cats = map(index,["sample","ego_pose","calibrated_sensor","sensor","instance","category"])
    labels = defaultdict(list)
    for a in table("sample_annotation"):
        labels[a["sample_token"]].append(a)
    groups = defaultdict(list)
    for d in table("sample_data"):
        if d["is_key_frame"]:
            cal = cals[d["calibrated_sensor_token"]]
            cam = sensors[cal["sensor_token"]]["channel"]
            if cam in c["cameras"]:
                groups[samples[d["sample_token"]]["scene_token"],cam].append(d)
    parts = split([s for s,_ in groups],c["seed"])
    keys = sorted(groups)
    random.Random(c["seed"]).shuffle(keys)
    used = Counter()
    totals = Counter(parts.values())
    for scene,cam in keys:
        part = parts[scene]
        quota = round(c["limit"]*totals[part]/len(parts))
        for d in sorted(groups[scene,cam],key=lambda d:d["timestamp"])[::c["stride"]]:
            if used[part]>=quota:
                break
            path = (root/d["filename"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(path)
            w,h = d["width"],d["height"]
            with Image.open(path) as im:
                if im.size!=(w,h):
                    raise ValueError(path)
                im.verify()
            pose,cal = poses[d["ego_pose_token"]],cals[d["calibrated_sensor_token"]]
            objects = []
            for a in labels[d["sample_token"]]:
                cat = category(cats[instances[a["instance_token"]]["category_token"]]["name"])
                if cat in c["classes"] and int(a["visibility_token"] or 0)>=c["visibility"]:
                    box = project(a,pose,cal,w,h)
                    if box:
                        objects.append(dict(category=cat,bbox=box,instance=a["instance_token"],
                                            annotation_id=a["token"],visibility=a["visibility_token"]))
            frames.append(dict(scene_token=scene,sample_token=d["sample_token"],sample_data_token=d["token"],
                camera_id=cam,timestamp=d["timestamp"],image_path=str(path),image_width=w,image_height=h,
                ego_pose=pose,calibration=cal,objects=objects,split=part,provenance="projected_3d"))
            used[part]+=1
    return validate(frames)
