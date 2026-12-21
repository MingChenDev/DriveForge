from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from .datasets import target


def iou(a,b):
    x,y,r,s = a
    u,v,w,h = b
    area = max(0,min(r,w)-max(x,u))*max(0,min(s,h)-max(y,v))
    return area/max(1e-9,(r-x)*(s-y)+(w-u)*(h-v)-area)


def match(a,b,threshold):
    if not a or not b:
        return []
    sims = np.array([[iou(x["bbox"],y["bbox"]) if x["category"]==y["category"] else -1 for y in b] for x in a])
    score = np.where(sims>=threshold,sims+min(sims.shape)+1,0)
    return [(int(i),int(j)) for i,j in zip(*linear_sum_assignment(-score)) if score[i,j]]


def track(frames,dets,c):
    groups = {}
    result = {}
    for f in sorted(frames,key=lambda f:f["timestamp"]):
        key = f["sample_data_token"]
        active = groups.setdefault((f["scene_token"],f["camera_id"]),{})
        boxes = [dict(b) for b in dets[key]]
        ids = list(active)
        links = {j:ids[i] for i,j in match(list(active.values()),boxes,c["iou"])}
        for tid in ids:
            active[tid]["age"]+=1
            if active[tid]["age"]>c["misses"]:
                del active[tid]
        for j,b in enumerate(boxes):
            tid = links.get(j,f"{key}-{j}")
            b.update(track_id=tid,new=j not in links)
            active[tid]=dict(b,age=0)
        result[key]=boxes
    return result


def pr(tp,npred,ngt):
    return dict(precision=tp/max(1,npred),recall=tp/max(1,ngt),f1=2*tp/max(1,npred+ngt))


def semantics(frames,answers,classes):
    stats = defaultdict(Counter)
    valid = exact = mae = 0
    for f in frames:
        a = answers[f["sample_data_token"]]["parsed"]
        g = target(f["objects"])["object_counts"]
        p = a["object_counts"] if a else {}
        valid+=bool(a)
        exact+=bool(a and g==p)
        for k in classes:
            stats[k].update(tp=int(k in g and k in p),npred=int(k in p),ngt=int(k in g))
            mae+=abs(g.get(k,0)-p.get(k,0)) if a else max(1,g.get(k,0))
    n = len(frames)
    per = {k:pr(**v) for k,v in stats.items()}
    totals = Counter()
    for v in stats.values():
        totals.update(v)
    return dict(per_class=per,micro=pr(**totals),macro_f1=sum(v["f1"] for v in per.values())/len(classes),
                micro_f1=pr(**totals)["f1"],valid_json=valid/n,exact=exact/n,count_mae=mae/n/len(classes))


def ap(frames,preds,cat,threshold):
    refs,order = {},[]
    for f in frames:
        k = f["sample_data_token"]
        refs[k]=[b for b in f["objects"] if b["category"]==cat]
        order.extend((k,b) for b in preds[k] if b["category"]==cat)
    n = sum(map(len,refs.values()))
    if not n:
        return None
    hits = []
    for k,b in sorted(order,key=lambda x:-x[1]["confidence"]):
        score,j = max(((iou(b["bbox"],r["bbox"]),i) for i,r in enumerate(refs[k])),default=(-1,0))
        hits.append(score>=threshold)
        if hits[-1]:
            refs[k].pop(j)
    if not hits:
        return 0.
    precision = np.cumsum(hits)/np.arange(1,len(hits)+1)
    return float(np.maximum.accumulate(precision[::-1])[::-1][hits].sum()/n)


def evaluate(frames,preds,classes):
    tp = total = gt = switches = fragments = idtp = 0
    errors,previous,lost = {},{},set()
    groups = defaultdict(Counter)
    for f in frames:
        k = f["sample_data_token"]
        g,p = f["objects"],preds[k]
        links = dict(match(g,p,.5))
        tp+=len(links)
        total+=len(p)
        gt+=len(g)
        errors[k]=not len(g)==len(links)==len(p)
        group = f["scene_token"],f["camera_id"]
        for i,a in enumerate(g):
            uid = group,a["instance"]
            if i in links:
                tid = p[links[i]]["track_id"]
                switches+=previous.get(uid,tid)!=tid
                fragments+=uid in lost
                lost.discard(uid)
                previous[uid]=tid
            elif uid in previous:
                lost.add(uid)
            for b in p:
                if a["category"]==b["category"] and iou(a["bbox"],b["bbox"])>=.5:
                    groups[group][a["instance"],b["track_id"]]+=1
    for pairs in groups.values():
        a,b = map(set,zip(*pairs))
        matrix = np.array([[pairs[i,j] for j in b] for i in a])
        idtp+=int(matrix[linear_sum_assignment(-matrix)].sum())
    aps = {k:[ap(frames,preds,k,t/100) for t in range(50,100,5)] for k in classes}
    mean = lambda xs: float(np.mean(xs)) if xs else None
    return dict(**pr(tp,total,gt),idf1=2*idtp/max(1,total+gt),switches=switches,fragmentation=fragments,
        ap50=mean([v[0] for v in aps.values() if v[0]!=None]),
        mAP=mean([x for v in aps.values() for x in v if x!=None]),
        per_class={k:dict(ap50=v[0],ap=mean(v) if v[0]!=None else None) for k,v in aps.items()}),errors
