"""Export complete, human-reviewed training frames. Never accept evaluation IDs."""
import argparse,json
from pathlib import Path
from driveforge.datasets import target,validate
import yaml

p=argparse.ArgumentParser()
p.add_argument("run",type=Path)
p.add_argument("reviews",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
cfg=yaml.safe_load((args.run/"config.yaml").read_bytes())
frames=json.loads((args.run/"frames.json").read_bytes())
train={f["sample_data_token"]:f for f in frames if f["split"]=="train"}
seen=set()
rows=[]
for line in args.reviews.read_text(encoding="utf8").splitlines():
    item=json.loads(line)
    k=item["frame_id"]
    if k in seen or k not in train or item["review_status"]!="verified" or not item["reviewer"].strip():
        raise ValueError(k)
    seen.add(k)
    objects=item["objects"]
    if any(o["category"] not in cfg["classes"] for o in objects):
        raise ValueError(k)
    train[k]["objects"]=objects
    rows.append(dict(frame_id=k,image=train[k]["image_path"],response=target(objects),
        reviewer=item["reviewer"],provenance="human_reviewed",objects=objects,
        prompt=cfg["prompt"]+", ".join(cfg["classes"])))
validate(frames)
with args.output.open("x",encoding="utf8") as file:
    for row in rows:
        file.write(json.dumps(row)+"\n")
