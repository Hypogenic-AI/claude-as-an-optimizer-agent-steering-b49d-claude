# Convert HF CIFAR-10 (datasets/cifar10) into airbench format: {images: uint8 NHWC, labels: int64, classes}
import torch, numpy as np
from datasets import load_from_disk
from collections import Counter
d = load_from_disk("datasets/cifar10")
classes = d["train"].features["label"].names
for split, fn in [("train","train.pt"),("test","test.pt")]:
    ds = d[split].with_format("numpy")
    imgs = np.stack([np.asarray(x) for x in d[split]["img"]]).astype(np.uint8)
    labels = torch.tensor(d[split]["label"], dtype=torch.long)
    torch.save({"images": torch.from_numpy(imgs), "labels": labels, "classes": classes}, f"datasets/cifar10_airbench/{fn}")
    print(split, imgs.shape, imgs.dtype, imgs.mean().round(2), sorted(Counter(labels.tolist()).items()))
