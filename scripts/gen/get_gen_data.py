"""Generalization study data: CIFAR-100 and SVHN (cropped digits) as single airbench-format .pt files per split,
plus the Qwen2.5-0.5B BASE model. Downloads go to a temporary directory that is deleted afterwards (file-count quota).
Output: datasets/{cifar100,svhn}/{train,test}.pt = {"images": uint8 [N,32,32,3], "labels": int64 [N], "classes": [...]}
        models/Qwen2.5-0.5B/ (config, tokenizer, model.safetensors)."""
import io, os, shutil, sys, tempfile
import numpy as np, pyarrow.parquet as pq, torch
from PIL import Image
from huggingface_hub import hf_hub_download, snapshot_download

def conv(path, img_col, lab_col):
    t = pq.read_table(path).to_pandas()
    imgs = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t[img_col]])
    return torch.from_numpy(imgs).contiguous(), torch.tensor(t[lab_col].values, dtype=torch.int64)

tmp = tempfile.mkdtemp(prefix="gen_dl_", dir="/tmp")
try:
    for name, repo, sub, ic, lc, ncls in [("cifar100", "uoft-cs/cifar100", "cifar100", "img", "fine_label", 100),
                                          ("svhn", "ufldl-stanford/svhn", "cropped_digits", "image", "label", 10)]:
        os.makedirs(f"datasets/{name}", exist_ok=True)
        for split in ("train", "test"):
            f = hf_hub_download(repo, f"{sub}/{split}-00000-of-00001.parquet", repo_type="dataset", cache_dir=tmp)
            x, y = conv(f, ic, lc)
            assert x.shape[1:] == (32, 32, 3) and x.dtype == torch.uint8, x.shape
            assert int(y.min()) == 0 and int(y.max()) == ncls - 1, (y.min(), y.max())
            torch.save(dict(images=x, labels=y, classes=list(range(ncls))), f"datasets/{name}/{split}.pt")
            print(name, split, tuple(x.shape), np.bincount(y.numpy())[:12], flush=True)
    if "--model" in sys.argv:
        d = "models/Qwen2.5-0.5B"
        snapshot_download("Qwen/Qwen2.5-0.5B", local_dir=d, cache_dir=tmp,
                          allow_patterns=["config.json", "generation_config.json", "merges.txt", "model.safetensors",
                                          "tokenizer.json", "tokenizer_config.json", "vocab.json", "LICENSE"])
        shutil.rmtree(f"{d}/.cache", ignore_errors=True)
        print(os.listdir(d))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
