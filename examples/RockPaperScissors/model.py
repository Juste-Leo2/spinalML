"""Compact PyTorch Rock-Paper-Scissors + Bounding Box detector compatible with SpinalML."""

from __future__ import annotations

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


CLASSES = ("empty", "rock", "paper", "scissors")
IMG_SIZE = 64
BOX_SCALE = 10.0


def preprocess_gray_64(gray_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert uint8 [64, 64] grayscale image to symmetric I8 and float32 [1, 64, 64] in [-1, 1]."""
    q = np.clip(gray_u8.astype(np.int32) - 128, -127, 127).astype(np.int8)
    x_f32 = (q.astype(np.float32) / 127.0)[None, :, :]
    return q, x_f32


class ConvBnRelu(nn.Module):
    def __init__(self, c_in: int, c_out: int, pool: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2) if pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn(self.conv(x)))
        return self.pool(out) if self.pool is not None else out


class RpsDetectorNet(nn.Module):
    """SpinalML-compatible 64x64 grayscale CNN predicting [4 classes, 4 box coords * 10]."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBnRelu(1, 4, pool=True),     # -> [4,  32, 32] (input 4K + out 4K = 8K words)
            ConvBnRelu(4, 12, pool=False),   # -> [12, 32, 32] (3K words, fits 1024..4096)
            ConvBnRelu(12, 16, pool=True),   # -> [16, 16, 16] (16->4K words fits 4096..8192)
            ConvBnRelu(16, 48, pool=False),  # -> [48, 16, 16] (3K words fits 1024..4096)
            ConvBnRelu(48, 64, pool=True),   # -> [64,  8,  8] (64->4K words fits 4096..8192)
            ConvBnRelu(64, 64, pool=True),   # -> [64,  4,  4] (1K words)
        )
        self.head = nn.Sequential(
            nn.Flatten(1),                   # -> 1024
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Linear(128, 8),               # [4 logits, 10*cx, 10*cy, 10*w, 10*h]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stem(x))

    def to_fused_export_model(self) -> nn.Module:
        """Return an inference-only clone with BatchNorm folded into Conv2d for clean ONNX export."""
        self.eval()
        layers = []
        for blk in self.stem:
            assert isinstance(blk, ConvBnRelu)
            layers.append(fuse_conv_bn_eval(blk.conv, blk.bn))
            layers.append(nn.ReLU())
            if blk.pool is not None:
                layers.append(nn.MaxPool2d(2, 2))
        layers.append(nn.Flatten(1))
        fc1 = nn.Linear(self.head[1].in_features, self.head[1].out_features)
        fc1.load_state_dict(self.head[1].state_dict())
        fc2 = nn.Linear(self.head[3].in_features, self.head[3].out_features)
        fc2.load_state_dict(self.head[3].state_dict())
        layers.extend([fc1, nn.ReLU(), fc2])
        fused = nn.Sequential(*layers).eval()
        return fused


def export_fused_onnx(model: RpsDetectorNet, onnx_path: str) -> None:
    """Fuse BatchNorm into Conv2d, verify float equivalence, and export opset-12 ONNX."""
    model_cpu = model.cpu().eval()
    fused = model_cpu.to_fused_export_model().cpu().eval()
    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        diff = float(torch.max(torch.abs(model_cpu(dummy) - fused(dummy))).item())
    if diff > 1e-4:
        raise RuntimeError(f"BN fusion mismatch too large: {diff}")

    torch.onnx.export(
        fused,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        do_constant_folding=True,
        dynamo=False,
    )


def decode_prediction(raw_vec: np.ndarray, conf_thresh: float = 0.45):
    """Decode length-8 model vector into (label_idx, label_name, conf, (cx, cy, w, h) or None)."""
    logits = raw_vec[:4].astype(np.float32)
    e = np.exp(logits - np.max(logits))
    probs = e / np.sum(e)
    cls_idx = int(np.argmax(probs))
    conf = float(probs[cls_idx])
    box = None
    if cls_idx > 0 and conf >= conf_thresh:
        cx, cy, w, h = np.clip(raw_vec[4:8] / BOX_SCALE, 0.0, 1.0)
        if w > 0.04 and h > 0.04:
            box = (float(cx), float(cy), float(w), float(h))
    return cls_idx, CLASSES[cls_idx], conf, box
