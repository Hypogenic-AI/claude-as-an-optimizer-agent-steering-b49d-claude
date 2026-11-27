"""Shared CIFAR-10 model (airbench-style CNN) used by every arm.

build_model()      -> untrained network (fp32, 10 outputs); no data access.
predict_logits()   -> logits [N,10] from raw uint8 NHWC images, with 4-view TTA (identity, hflip, 1px-shifted identity, 1px-shifted hflip).
"""
import torch
from torch import nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


class ConvGroup(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = F.gelu(self.norm1(self.pool(self.conv1(x))))
        return F.gelu(self.norm2(self.conv2(x)))


class CifarNet(nn.Module):
    """airbench94 topology: fixed 2x2 patch-whitening conv + 3 conv groups + linear head."""

    def __init__(self, widths=(64, 256, 256)):
        super().__init__()
        ww = 2 * 3 * 2 * 2
        self.whiten = nn.Conv2d(3, ww, 2, padding=0, bias=True)
        self.whiten.weight.requires_grad = False  # set from data patches at train start
        self.block1 = ConvGroup(ww, widths[0])
        self.block2 = ConvGroup(widths[0], widths[1])
        self.block3 = ConvGroup(widths[1], widths[2])
        self.head = nn.Linear(widths[2], 10, bias=False)

    @torch.no_grad()
    def init_whiten(self, x, eps=5e-4):
        c, (h, w) = x.shape[1], self.whiten.weight.shape[2:]
        patches = x.unfold(2, h, 1).unfold(3, w, 1).transpose(1, 3).reshape(-1, c, h, w).float()
        pf = patches.view(len(patches), -1)
        cov = (pf.T @ pf) / len(pf)
        evals, evecs = torch.linalg.eigh(cov, UPLO="U")
        scaled = evecs.T.reshape(-1, c, h, w) / torch.sqrt(evals.view(-1, 1, 1, 1) + eps)
        self.whiten.weight.data[:] = torch.cat((scaled, -scaled))

    def forward(self, x):
        x = F.gelu(self.whiten(x))
        x = self.block3(self.block2(self.block1(x)))
        x = F.adaptive_max_pool2d(x, 1).flatten(1)
        return self.head(x)


def build_model() -> "torch.nn.Module":
    """Return a freshly constructed, untrained CIFAR-10 network (10 outputs)."""
    return CifarNet()


def preprocess(images: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """uint8 NHWC [0,255] -> normalized float NCHW."""
    x = images.to(dtype) / 255.0
    mean = torch.tensor(CIFAR_MEAN, device=x.device, dtype=dtype).view(1, 1, 1, 3)
    std = torch.tensor(CIFAR_STD, device=x.device, dtype=dtype).view(1, 1, 1, 3)
    return ((x - mean) / std).permute(0, 3, 1, 2).contiguous()


def _translate(x, dy, dx):
    """Shift NCHW batch by (dy, dx) pixels (|d| <= 1) with reflect padding; deterministic."""
    xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
    h, w = x.shape[-2:]
    return xp[:, :, 1 - dy:1 - dy + h, 1 - dx:1 - dx + w]


def predict_logits(model: "torch.nn.Module", images: "torch.Tensor") -> "torch.Tensor":
    """Return class logits [N,10] for raw uint8 NHWC CIFAR-10 images.

    v5 4-view TTA, equal weights: identity, horizontal flip, identity shifted by (-1,-1), and the horizontal flip
    shifted by (+1,+1); 1px shifts use reflect padding. (v3: flip-only, 2 views; v4: 6 views.) Views are run one at a
    time (peak memory as for a single view) and averaged. Deterministic, works on CPU and CUDA, any 1 <= N <= 1000.
    Same function for every arm and for all in-harness validation.
    """
    dtype = next(model.parameters()).dtype
    x = preprocess(images, dtype)
    xf = x.flip(-1)
    out = model(x).float()
    out = out + model(xf).float()
    out = out + model(_translate(x, -1, -1)).float()
    out = out + model(_translate(xf, 1, 1)).float()
    return out / 4
