import json
import time
from pathlib import Path
import torch
from PIL import Image
from .datasets import parse,target
from .world_model import save
from .evaluation import iou

QWEN = "Qwen/Qwen2.5-VL-3B-Instruct"
DINO = "IDEA-Research/grounding-dino-tiny"


def load(c,training=False,adapter=None):
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    from peft import LoraConfig,get_peft_model,PeftModel
    path = c["qwen"]
    proc = AutoProcessor.from_pretrained(path,local_files_only=True,max_pixels=c["pixels"])
    proc.tokenizer.padding_side="left"
    dtype = torch.bfloat16 if c["device"]=="cuda" and torch.cuda.is_bf16_supported() else torch.float32
    kwargs={}
    if c.get("qlora"):
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        kwargs["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path,local_files_only=True,
        torch_dtype=dtype,device_map={"":c["device"]},attn_implementation="sdpa",**kwargs)
    if training:
        if kwargs:
            model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
        model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model = get_peft_model(model,LoraConfig(r=c["rank"],lora_alpha=2*c["rank"],
            task_type="CAUSAL_LM",target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)$"))
    elif adapter:
        model = PeftModel.from_pretrained(model,adapter)
    return proc,model


def encode(proc,c,frames,train=False):
    prompt = c["prompt"]+", ".join(c["classes"])
    msg = [dict(role="user",content=[dict(type="image"),dict(type="text",text=prompt)])]
    prefix = proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    images = [Image.open(f["image_path"]).convert("RGB") for f in frames]
    def batch(texts):
        return proc(text=texts,images=images,padding=True,return_tensors="pt")
    x = batch([prefix]*len(images))
    if train:
        ans = json.dumps(target(frames[0]["objects"]),sort_keys=True)
        full = batch([proc.apply_chat_template(msg+[dict(role="assistant",content=ans)],tokenize=False,add_generation_prompt=False)])
        n = x.input_ids.size(1)
        if not torch.equal(full.input_ids[:,:n],x.input_ids) or not n<full.input_ids.size(1)<=c["length"]:
            raise ValueError("template prefix mismatch or sequence too long")
        full["labels"]=full.input_ids.clone()
        full.labels[:,:n]=-100
        x=full
    return x.to(c["device"])


def fit(c,frames,out,log):
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    proc,m = load(c,True)
    params = [p for p in m.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    if not count:
        raise RuntimeError("no adapters")
    opt = torch.optim.AdamW(params,lr=c["lr"])
    train,val = [[f for f in frames if f["split"]==s] for s in ("train","val")]
    if c.get("reviews"):
        by_id={f["sample_data_token"]:f for f in train}
        for line in Path(c["reviews"]).read_text(encoding="utf8").splitlines():
            row=json.loads(line)
            if row["provenance"]!="human_reviewed" or not row["reviewer"].strip():
                raise ValueError("review provenance required")
            by_id[row["frame_id"]]["objects"]=row["objects"]
    path = out/"adapter.pt"
    state = dict(epoch=0,wait=0,best=float("inf"),steps=0)
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        set_peft_model_state_dict(m,state["last"])
        opt.load_state_dict(state["optimizer"])
    for e in range(state["epoch"],c["vlm_epochs"]):
        if state["wait"]>=c["patience"]:
            break
        if (out/"tuned.jsonl").exists():
            raise ValueError("Cannot continue training with cached tuned predictions. Use a new run.")
        torch.manual_seed(c["seed"]+e)
        start = time.perf_counter()
        m.train()
        losses=[]
        for group in torch.randperm(len(train)).split(c["accumulate"]):
            opt.zero_grad()
            for i in group:
                loss = m(**encode(proc,c,[train[int(i)]],True)).loss
                losses.append(loss.item())
                (loss/len(group)).backward()
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if not state["steps"] and not norm.item():
                raise RuntimeError("zero first gradient")
            opt.step()
            state["steps"]+=1
        m.eval()
        with torch.no_grad():
            v = sum(m(**encode(proc,c,[f],True)).loss.item() for f in val)/len(val)
        state["wait"]+=1
        if v<state["best"]:
            m.save_pretrained(out/"adapter")
            state.update(best=v,wait=0)
        state.update(epoch=e+1,last=get_peft_model_state_dict(m),optimizer=opt.state_dict())
        save(state,path)
        log("qwen",e+1,sum(losses)/len(train),v,time.perf_counter()-start)
    return dict(trainable=count,steps=state["steps"],best=state["best"])


@torch.inference_mode()
def infer(c,frames,out,kind):
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
    detector = kind=="dino"
    path = out/(kind+".jsonl")
    results = {}
    if path.exists():
        with path.open("rb+") as file:
            while line:=file.readline():
                if not line.endswith(b"\n"):
                    file.truncate(file.tell()-len(line))
                    break
                results.update(json.loads(line))
    todo=[f for f in frames if f["sample_data_token"] not in results]
    if not todo:
        return results
    if detector:
        proc = AutoProcessor.from_pretrained(c["dino"],local_files_only=True)
        m = AutoModelForZeroShotObjectDetection.from_pretrained(c["dino"],local_files_only=True).to(c["device"])
        revision = Path(c["dino"],"revision.txt").read_text().strip()
    else:
        proc,m = load(c,adapter=out/"adapter" if kind=="tuned" else None)
    m.eval()
    size=c["infer_batch"]
    with path.open("a",encoding="utf8") as file:
        for i in range(0,len(todo),size):
            fs=todo[i:i+size]
            start=time.perf_counter()
            if detector:
                images=[Image.open(f["image_path"]).convert("RGB") for f in fs]
                x=proc(images=images,text=[c["classes"] for f in fs],return_tensors="pt",padding=True).to(c["device"])
                outputs=proc.post_process_grounded_object_detection(m(**x),x.input_ids,threshold=c["threshold"],
                    target_sizes=[im.size[::-1] for im in images])
                values=[]
                for f,r in zip(fs,outputs):
                    boxes=[]
                    for score,label,box in sorted(zip(r["scores"].tolist(),r["text_labels"],r["boxes"].tolist()),reverse=True):
                        box=[min(max(0,v),lim) for v,lim in zip(box,[f["image_width"],f["image_height"]]*2)]
                        if label in c["classes"] and box[2]>box[0] and box[3]>box[1] and not any(
                            b["category"]==label and iou(box,b["bbox"])>.5 for b in boxes):
                            boxes.append(dict(category=label,bbox=box,confidence=score,frame_id=f["sample_data_token"],
                                              source_model=DINO,revision=revision))
                    values.append(boxes)
            else:
                x=encode(proc,c,fs)
                ids=m.generate(**x,do_sample=False,max_new_tokens=192)
                texts=proc.batch_decode(ids[:,x.input_ids.size(1):],skip_special_tokens=True)
                values=[dict(raw=t,parsed=parse(t,c["classes"]),seconds=(time.perf_counter()-start)/len(fs)) for t in texts]
            for f,v in zip(fs,values):
                item={f["sample_data_token"]:v}
                results.update(item)
                file.write(json.dumps(item)+"\n")
                file.flush()
    return results
