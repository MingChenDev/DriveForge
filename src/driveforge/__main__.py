import argparse,csv,json,platform,random,shutil,subprocess,time,traceback,warnings
from pathlib import Path
from collections import Counter
from importlib import metadata
import yaml
import torch
import numpy as np
from . import datasets,world_model,vlm,evaluation,curation

STAGES="prepare-data extract-latents train-world-model evaluate-world-model train-vlm evaluate-vlm detect track autogt mine-hard-examples report".split()


def doctor():
    gpu=torch.cuda.is_available()
    if gpu:
        x=torch.ones(4,device="cuda",requires_grad=True)
        (x@x).backward()
        if not torch.all(x.grad==2):
            raise RuntimeError("CUDA check failed")
    return dict(platform=platform.platform(),python=platform.python_version(),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if gpu else None,cuda_backward=gpu,
        free_bytes=shutil.disk_usage(".").free,packages={p.name:p.version for p in metadata.distributions()})


def write(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(data,encoding="utf8")
    tmp.replace(path)


def experiment(cmd,c,out):
    out.mkdir(parents=True,exist_ok=True)
    def get(name):
        return json.loads((out/name).read_bytes())
    def put(name,obj):
        write(out/name,json.dumps(obj,allow_nan=False,indent=2))
    def lines(name,rows):
        write(out/name,"".join(json.dumps(r)+"\n" for r in rows))
    def log(*row):
        with (out/"training_history.csv").open("a",newline="") as file:
            csv.writer(file).writerow(row)
    cfg=out/"config.yaml"
    syn=c["version"]=="synthetic"
    if cfg.exists():
        if yaml.safe_load(cfg.read_bytes())!=c:
            raise ValueError("configuration changed, choose a new run")
    else:
        if any(out.iterdir()):
            raise FileExistsError(out)
        write(cfg,yaml.safe_dump(c))
        log("model","epoch","train","validation","seconds")
    if (out/"metrics.json").exists():
        metrics=get("metrics.json")
    else:
        commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()
        metrics=dict(id=out.name,synthetic=syn,git=commit or None,hardware=doctor(),events=[],models={})
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    if c["device"]=="cpu":
        torch.set_num_threads(2)
    for stage in STAGES if cmd=="benchmark" else [cmd]:
        start=time.perf_counter()
        event=dict(stage=stage)
        metrics["events"].append(event)
        if c["device"]=="cuda":
            torch.cuda.reset_peak_memory_stats()
        with warnings.catch_warnings(record=True) as caught:
            try:
                if stage=="prepare-data" and not (out/"frames.json").exists():
                    put("frames.json",datasets.prepare(c,out))
                frames=datasets.validate(get("frames.json"))
                held=[f for f in frames if f["split"]=="held"]
                metrics["samples"]=Counter(f["split"] for f in frames)
                metrics["categories"]=Counter(b["category"] for f in frames for b in f["objects"])
                if stage=="prepare-data":
                    lines("instructions.jsonl",(dict(frame_id=f["sample_data_token"],image=f["image_path"],
                        prompt=c["prompt"]+", ".join(c["classes"]),response=datasets.target(f["objects"])) for f in frames if f["split"]=="train"))
                if stage=="extract-latents" and not (out/"latents.pt").exists():
                    world_model.save(world_model.extract(c,frames),out/"latents.pt")
                    metrics["models"]["encoder"]="synthetic sine" if syn else "ResNet18 f37072fd"
                if stage in ("train-world-model","evaluate-world-model"):
                    metrics["world"],res=world_model.run(c,frames,out,stage.startswith("train"),log)
                    put("residuals.json",res)
                if not syn and stage in ("train-vlm","evaluate-vlm","detect"):
                    key="dino" if stage=="detect" else "qwen"
                    rev=Path(c[key],"revision.txt").read_text().strip()
                    model=[vlm.DINO if key=="dino" else vlm.QWEN,rev]
                    if metrics["models"].setdefault(key,model)!=model:
                        raise ValueError("changed weights")
                if stage=="train-vlm":
                    if syn:
                        event["skipped"]="no synthetic VLM training"
                    else:
                        metrics["adapter"]=vlm.fit(c,frames,out,log)
                if stage=="evaluate-vlm":
                    if syn:
                        answers={f["sample_data_token"]:dict(parsed=None) for f in frames}
                    else:
                        for name in ("baseline","tuned"):
                            if name=="tuned" and not (out/"adapter").exists():
                                break
                            cache=out/(name+".jsonl")
                            fresh=not cache.exists()
                            if fresh and c["device"]=="cuda":
                                torch.cuda.empty_cache()
                                torch.cuda.reset_peak_memory_stats()
                            previous=metrics.get(name,{})
                            answers=vlm.infer(c,frames,out,name)
                            metrics[name]=evaluation.semantics(held,answers,c["classes"])
                            if fresh and c["device"]=="cuda":
                                metrics[name]["peak_bytes"]=torch.cuda.max_memory_allocated()
                            elif "peak_bytes" in previous:
                                metrics[name]["peak_bytes"]=previous["peak_bytes"]
                            metrics[name]["latency_s"]=np.mean([answers[f["sample_data_token"]]["seconds"] for f in held])
                    put("answers.json",answers)
                if stage=="detect":
                    if syn:
                        det={}
                        for f in frames:
                            k=f["sample_data_token"]
                            i=f["timestamp"]//500000
                            det[k]=[] if i%7==0 else [dict(category="car",bbox=[i+1,20,i+31,50],
                                confidence=.8,frame_id=k,source_model="synthetic",revision="fixture")]
                    else:
                        det=vlm.infer(c,frames,out,"dino")
                    put("detections.json",det)
                if stage=="track":
                    tracks=evaluation.track(frames,get("detections.json"),c)
                    put("tracks.json",tracks)
                    scores,errors=evaluation.evaluate(held,tracks,c["classes"])
                    if not syn:
                        metrics["detection_tracking"]=scores
                    put("errors.json",errors)
                if stage=="autogt":
                    rows,coco=curation.export(frames,get("tracks.json"),get("answers.json"),c)
                    lines("candidates.jsonl",rows)
                    put("coco.json",coco)
                    metrics["pseudo_labels"]=len(rows)
                if stage=="mine-hard-examples":
                    inputs=get("tracks.json"),get("answers.json"),get("residuals.json"),c
                    ranked=curation.rank(held,*inputs)
                    train=curation.rank([f for f in frames if f["split"]=="train"],*inputs)
                    lines("train_review.jsonl",train[:max(1,round(len(train)*c["budget"]))])
                    put("ranking.json",ranked)
                    audit=curation.audit(ranked,get("errors.json"),c["budget"])
                    lines("review.jsonl",ranked[:audit["selected"]["n"]])
                    if not syn:
                        metrics["review"]=audit
                if stage in ("report","dashboard"):
                    from .visualization import render
                    render(out,metrics,frames,stage=="dashboard")
            except Exception:
                event["error"]=traceback.format_exc()
                raise
            finally:
                event.update(seconds=time.perf_counter()-start,warnings=[str(w.message) for w in caught])
                if c["device"]=="cuda":
                    event["peak_bytes"]=torch.cuda.max_memory_allocated()
                metrics["checkpoints"]=[str(p) for p in out.glob("*.pt") if p.name!="latents.pt"]
                put("metrics.json",metrics)
        print(stage,out,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=STAGES+["doctor","benchmark","dashboard"])
    p.add_argument("--config",type=Path,default=Path("configs/mini.yaml"))
    p.add_argument("--run",type=Path,default=Path("experiments/mini"))
    args=p.parse_args()
    if args.command=="doctor":
        print(json.dumps(doctor(),indent=2))
        return
    c=yaml.safe_load(Path("configs/mini.yaml").read_bytes())|yaml.safe_load(args.config.read_bytes())
    if not 0<c["budget"]<=1 or min(c["weights"])<0 or sum(c["weights"])<=0 or len(c["weights"])!=5:
        p.error("invalid review budget or weights")
    if min(c[k] for k in ("context","horizon","stride","batch","infer_batch","accumulate","epochs","vlm_epochs"))<1:
        p.error("sizes and epoch counts must be positive")
    experiment(args.command,c,args.run)


if __name__=="__main__":
    main()
