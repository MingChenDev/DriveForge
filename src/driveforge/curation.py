import math
from statistics import mean
from pydantic import BaseModel,Field
from typing import Literal


class Candidate(BaseModel):
    annotation_id:str
    frame_id:str
    category:str
    bbox:tuple[float,float,float,float]
    confidence:float=Field(ge=0,le=1)
    track_id:str
    source_model:str
    revision:str
    review_status:Literal["unreviewed"]="unreviewed"
    pipeline_version:str="0.1.0"


def export(frames,tracks,answers,c):
    rows=[]
    cats=c["classes"]
    coco=dict(images=[],annotations=[],categories=[dict(id=i,name=k) for i,k in enumerate(cats,1)])
    for i,f in enumerate(frames,1):
        k=f["sample_data_token"]
        coco["images"].append(dict(id=i,file_name=f["image_path"] or k,width=f["image_width"],height=f["image_height"]))
        for j,b in enumerate(tracks[k]):
            if b["confidence"]<c["threshold"]:
                continue
            a=Candidate(annotation_id=f"{k}:{j}",**b).model_dump()
            x,y,r,s=a["bbox"]
            if not (0<=x<r<=f["image_width"] and 0<=y<s<=f["image_height"] and a["frame_id"]==k):
                raise ValueError(k)
            sem=answers[k]["parsed"]
            a.update(semantic_support=a["category"] in sem["objects_present"] if sem else None,provenance="pseudo")
            rows.append(a)
            coco["annotations"].append(dict(**{**a,"bbox":[x,y,r-x,s-y]},id=len(rows),image_id=i,
                category_id=cats.index(a["category"])+1,area=(r-x)*(s-y),iscrowd=0))
    return rows,coco


def rank(frames,tracks,answers,residuals,c):
    ranked=[]
    for f in frames:
        k=f["sample_data_token"]
        if k not in residuals:
            continue
        boxes=tracks[k]
        sem=answers[k]["parsed"]
        a=set(sem["objects_present"]) if sem else set()
        b={o["category"] for o in boxes}
        err=mean(residuals[k]["errors"])
        signals=[err/(1+err),1-mean(o["confidence"] for o in boxes) if boxes else 0,
                 len(a^b)/max(1,len(a|b)),sum(o["new"] for o in boxes)/max(1,len(boxes)),int(not sem)]
        score=sum(x*w for x,w in zip(signals,c["weights"],strict=True))/sum(c["weights"])
        ranked.append(dict(frame_id=k,score=score,residual=err,signals=signals,disagreement=sorted(a^b),review_status="unreviewed"))
    return sorted(ranked,key=lambda r:-r["score"])


def audit(rows,errors,budget):
    flags=[errors[r["frame_id"]] for r in rows]
    rate=mean(flags)
    def at(b):
        n=math.ceil(len(flags)*b)
        hits=sum(flags[:n])
        return dict(n=n,hits=hits,precision=hits/n,recall=hits/sum(flags) if sum(flags) else None,
            random_expected=rate,random_hits=n*rate,enrichment=hits/n/rate if rate else None)
    return dict(selected=at(budget),curve={str(b):at(b) for b in (.05,.1,.2,.5,1)})
