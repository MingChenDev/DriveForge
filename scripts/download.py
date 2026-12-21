"""Explicit network bootstrap. Run only after checking free space."""
from pathlib import Path
from huggingface_hub import snapshot_download,model_info
from torch.hub import download_url_to_file

for folder,name in [("qwen","Qwen/Qwen2.5-VL-3B-Instruct"),("dino","IDEA-Research/grounding-dino-tiny")]:
    dest=Path("models",folder)
    if dest.exists():
        raise FileExistsError(dest)
    sha=model_info(name).sha
    snapshot_download(name,revision=sha,local_dir=dest,allow_patterns=["*.json","*.safetensors","*.txt","*.jinja","*.model"])
    (dest/"revision.txt").write_text(sha)
path=Path("models/resnet18-f37072fd.pth")
if not path.exists():
    download_url_to_file("https://download.pytorch.org/models/resnet18-f37072fd.pth",str(path),hash_prefix="f37072fd")
