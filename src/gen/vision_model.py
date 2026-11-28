"""Generalization study: the CIFAR-10 CNN family (src/cifar_model.CifarNet, unchanged) adapted to another 32x32 dataset.

Only three things differ from src/cifar_model.py, all set once per task by configure():
  * the output layer (num_classes outputs),
  * the per-channel normalisation constants of the dataset,
  * whether horizontal flips are used (no flips for SVHN digits): test-time views are then identity + three 1-px shifts.
src/cifar_model.py itself (the scored CIFAR-10 entry point) is NOT modified.
"""
import os, sys
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cifar_model import CifarNet, _translate  # noqa: E402

CFG = dict(num_classes=10, mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616), flip=True)


def configure(num_classes, mean, std, flip):
    CFG.update(num_classes=int(num_classes), mean=tuple(mean), std=tuple(std), flip=bool(flip))


def build_model() -> nn.Module:
    m = CifarNet()
    m.head = nn.Linear(m.head.in_features, CFG["num_classes"], bias=False)
    return m


def preprocess(images: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    x = images.to(dtype) / 255.0
    mean = torch.tensor(CFG["mean"], device=x.device, dtype=dtype).view(1, 1, 1, 3)
    std = torch.tensor(CFG["std"], device=x.device, dtype=dtype).view(1, 1, 1, 3)
    return ((x - mean) / std).permute(0, 3, 1, 2).contiguous()


def predict_logits(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """4-view TTA. flip=True: identical to src/cifar_model.predict_logits (identity, hflip, id shift(-1,-1), hflip shift(+1,+1)).
    flip=False (digits): identity, shift(-1,-1), shift(+1,+1), shift(+1,-1)."""
    dtype = next(model.parameters()).dtype
    x = preprocess(images, dtype)
    if CFG["flip"]:
        xf = x.flip(-1)
        out = model(x).float() + model(xf).float() + model(_translate(x, -1, -1)).float() + model(_translate(xf, 1, 1)).float()
    else:
        out = (model(x).float() + model(_translate(x, -1, -1)).float() + model(_translate(x, 1, 1)).float()
               + model(_translate(x, 1, -1)).float())
    return out / 4
