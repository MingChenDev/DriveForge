import time
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image


def extract(c, frames):
    if c["version"]=="synthetic":
        t = torch.tensor([f["timestamp"]/5e5+int(f["scene_token"])*4 for f in frames])
        return torch.sin(t[:,None]*torch.linspace(.05,.45,c["dim"]))
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18()
    model.load_state_dict(torch.load(c["encoder"],map_location="cpu",weights_only=True))
    model.fc = nn.Identity()
    model.eval().requires_grad_(False).to(c["device"])
    transform = ResNet18_Weights.DEFAULT.transforms()
    if not 1<=c["dim"]<=512:
        raise ValueError("dim must be 1..512")
    chunks = []
    for i in range(0,len(frames),c["batch"]):
        x = torch.stack([transform(Image.open(f["image_path"]).convert("RGB")) for f in frames[i:i+c["batch"]]])
        chunks.append(model(x.to(c["device"]))[:,:c["dim"]].cpu())
    return torch.cat(chunks)


def windows(frames, c, part):
    n = c["context"]+c["horizon"]
    result = []
    for i in range(len(frames)-n+1):
        block = frames[i:i+n]
        if block[0]["split"]==part and all(
            (a["camera_id"],a["scene_token"])==(b["camera_id"],b["scene_token"])
            and .35*c["stride"]<= (b["timestamp"]-a["timestamp"])/1e6 <= .65*c["stride"]
            for a,b in zip(block,block[1:])):
            result.append(list(range(i,i+n)))
    if not result:
        raise ValueError(f"No complete windows in {part}")
    return torch.tensor(result)


class Forecast(nn.Module):
    def __init__(self,c:dict,kind="transformer"):
        super().__init__()
        d,h,n,k = (c[x] for x in ("dim","hidden","context","horizon"))
        self.shape = (-1,k,d)
        self.linear = kind=="linear"
        if self.linear:
            self.net = nn.Linear(n*d,k*d)
        else:
            self.pos = nn.Parameter(torch.randn(1,n,h)*.02)
            self.embed = nn.Linear(d,h)
            self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(h,4,4*h,.1,batch_first=True),2)
            self.head = nn.Linear(h,k*d)

    def forward(self,x:torch.Tensor):
        y = self.net(x.flatten(1)) if self.linear else self.head(self.blocks(self.embed(x)+self.pos)[:,-1])
        return y.reshape(self.shape)+x[:,-1:]


def save(obj,path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def run(c,frames,out,train,log):
    z = torch.load(out/"latents.pt",weights_only=True)
    tr = z[[f["split"]=="train" for f in frames]]
    z = ((z-tr.mean(0))/tr.std(0,unbiased=False).clamp_min(1e-4)).to(c["device"])
    n = c["context"]
    idx = {p:windows(frames,c,p) for p in ("train","val","held")}
    metrics = {"windows":{p:len(v) for p,v in idx.items()}}
    residuals = {}
    for kind in ("persistence","linear","transformer"):
        path = out/(kind+".pt")
        model = None
        if kind!="persistence":
            model = Forecast(c,kind).to(z.device)
            opt = torch.optim.AdamW(model.parameters(),lr=.001)
            state = dict(epoch=0,best=float("inf"),wait=0)
            if path.exists():
                state = torch.load(path,map_location="cpu",weights_only=True)
                model.load_state_dict(state["last"])
                opt.load_state_dict(state["optimizer"])
        @torch.no_grad()
        def predict(part):
            if model is not None:
                model.eval()
            result = []
            for rows in idx[part].split(c["batch"]):
                x = z[rows[:,:n]]
                result.append(model(x) if model is not None else x[:,-1:].expand(-1,c["horizon"],-1))
            return torch.cat(result).cpu()
        if model is not None:
            if train:
                for epoch in range(state["epoch"],c["epochs"]):
                    if state["wait"]>=c["patience"]:
                        break
                    torch.manual_seed(c["seed"]+epoch)
                    start = time.perf_counter()
                    model.train()
                    total = 0
                    rows = idx["train"]
                    for b in rows[torch.randperm(len(rows))].split(c["batch"]):
                        opt.zero_grad()
                        loss = F.mse_loss(model(z[b[:,:n]]),z[b[:,n:]])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        opt.step()
                        total += loss.item()*len(b)
                    val = F.mse_loss(predict("val"),z[idx["val"][:,n:]].cpu()).item()
                    state["wait"]+=1
                    if val<state["best"]:
                        state.update(best=val,wait=0,weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
                    state.update(epoch=epoch+1,last=model.state_dict(),optimizer=opt.state_dict())
                    save(state,path)
                    log(kind,epoch+1,total/len(rows),val,time.perf_counter()-start)
            model.load_state_dict(state["weights"])
        pred = predict("held")
        truth = z[idx["held"][:,n:]].cpu()
        diff = pred-truth
        mse = diff.square().mean().item()
        base = metrics.get("persistence",{}).get("mse",mse)
        metrics[kind] = dict(mse=mse,mae=diff.abs().mean().item(),
            cosine=F.cosine_similarity(pred,truth,dim=-1).mean().item(),
            horizon=diff.square().mean((0,2)).tolist(),gain=1-mse/base if base else None)
        if kind=="transformer":
            for part in ("held","train"):
                predictions = pred if part=="held" else predict(part)
                collect(residuals,frames,idx[part],z,n,predictions)
    return metrics,residuals


def collect(residuals,frames,rows,z,n,predictions):
    for row,p in zip(rows,predictions):
        y=z[row[n:]].cpu()
        for j,t,a in zip(row[n:],y,p):
            key = frames[int(j)]["sample_data_token"]
            item = residuals.setdefault(key,dict(errors=[],observed=t[:2].tolist(),predicted=a[:2].tolist()))
            item["errors"].append((a-t).square().mean().item())
