"""Train the 64x64 grayscale Rock-Paper-Scissors + bounding-box detector on GPU."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import BOX_SCALE, CLASSES, IMG_SIZE, RpsDetectorNet, export_fused_onnx, preprocess_gray_64


ROOT = Path(__file__).resolve().parent
CUSTOM_DIR = ROOT / "data" / "custom"

SampleRecord = Tuple[Path, int, Optional[Tuple[float, float, float, float]]]


def _parse_yolo_label(lbl_path: Path) -> Tuple[int, Optional[Tuple[float, float, float, float]]]:
    """Return (cls_1_to_3, (cx, cy, w, h)) for largest box, or (0, None) if empty."""
    if not lbl_path.exists():
        return 0, None
    best_area = -1.0
    best: Optional[Tuple[int, Tuple[float, float, float, float]]] = None
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        yolo_cls = int(float(parts[0]))
        if yolo_cls not in (0, 1, 2):
            continue
        cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        area = max(0.0, w) * max(0.0, h)
        if area > best_area:
            best_area = area
            best = (yolo_cls + 1, (cx, cy, w, h))
    if best is None:
        return 0, None
    return best[0], best[1]


def _collect_custom_splits(val_ratio: float = 0.15, seed: int = 42) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Collect data/custom/{images,labels}/{empty,rock,paper,scissors} with stratified split."""
    if not (CUSTOM_DIR / "images").exists():
        return [], []
    rng = np.random.default_rng(seed)
    train_recs: List[SampleRecord] = []
    val_recs: List[SampleRecord] = []

    for cls_idx, cname in enumerate(CLASSES):
        img_dir = CUSTOM_DIR / "images" / cname
        lbl_dir = CUSTOM_DIR / "labels" / cname
        if not img_dir.exists():
            continue
        cls_recs: List[SampleRecord] = []
        for img_p in sorted(img_dir.iterdir()):
            if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            parsed_cls, box = _parse_yolo_label(lbl_dir / f"{img_p.stem}.txt")
            cls_eff = 0 if cls_idx == 0 else parsed_cls
            if cls_idx > 0 and box is None:
                continue
            cls_recs.append((img_p, cls_eff, box))
        if not cls_recs:
            continue
        perm = rng.permutation(len(cls_recs))
        n_val = max(1, int(round(len(cls_recs) * val_ratio))) if len(cls_recs) >= 5 else 0
        val_idx = set(perm[:n_val].tolist())
        for i, rec in enumerate(cls_recs):
            (val_recs if i in val_idx else train_recs).append(rec)

    return train_recs, val_recs


class RpsCustomDataset(Dataset):
    def __init__(self, records: List[SampleRecord], augment: bool = True):
        self.augment = augment
        self.rng = np.random.default_rng(42)
        self.samples: List[Tuple[np.ndarray, int, Optional[Tuple[float, float, float, float]]]] = []
        for img_path, cls_id, box in records:
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            self.samples.append((gray, cls_id, box))

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_shift_scale(
        self,
        gray: np.ndarray,
        box: Optional[Tuple[float, float, float, float]],
    ) -> Tuple[np.ndarray, Optional[Tuple[float, float, float, float]]]:
        """Scale and translate the image using BORDER_REPLICATE (seamless on plain backgrounds)."""
        h, w = gray.shape
        scale = float(self.rng.uniform(0.75, 1.15))
        if box is not None:
            cx, cy, bw, bh = box
            # Bound shift so the hand stays inside the frame
            max_dx = max(0.0, 0.45 - abs(cx - 0.5) * scale)
            max_dy = max(0.0, 0.45 - abs(cy - 0.5) * scale)
            tx = float(self.rng.uniform(-max_dx, max_dx)) * w
            ty = float(self.rng.uniform(-max_dy, max_dy)) * h
        else:
            tx = float(self.rng.uniform(-0.1, 0.1)) * w
            ty = float(self.rng.uniform(-0.1, 0.1)) * h

        M = np.float32([
            [scale, 0.0, (1.0 - scale) * (w / 2.0) + tx],
            [0.0, scale, (1.0 - scale) * (h / 2.0) + ty],
        ])
        warped = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)

        if box is None:
            return warped, None

        ncx = ((box[0] - 0.5) * scale + 0.5) + tx / w
        ncy = ((box[1] - 0.5) * scale + 0.5) + ty / h
        nw = box[2] * scale
        nh = box[3] * scale
        x1 = float(np.clip(ncx - nw / 2.0, 0.0, 1.0))
        y1 = float(np.clip(ncy - nh / 2.0, 0.0, 1.0))
        x2 = float(np.clip(ncx + nw / 2.0, 0.0, 1.0))
        y2 = float(np.clip(ncy + nh / 2.0, 0.0, 1.0))
        return warped, ((x1 + x2) / 2.0, (y1 + y2) / 2.0, max(0.02, x2 - x1), max(0.02, y2 - y1))

    def __getitem__(self, idx: int):
        gray, cls_id, box = self.samples[idx]

        if self.augment:
            if self.rng.random() < 0.8:
                gray, box = self._augment_shift_scale(gray, box)
            if self.rng.random() < 0.5:
                gray = cv2.flip(gray, 1)
                if box is not None:
                    box = (1.0 - box[0], box[1], box[2], box[3])

        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        if self.augment:
            alpha = float(self.rng.uniform(0.75, 1.25))
            beta = float(self.rng.uniform(-24.0, 24.0))
            aug = resized.astype(np.float32) * alpha + beta
            if self.rng.random() < 0.25:
                aug += self.rng.normal(0.0, 4.0, size=aug.shape).astype(np.float32)
            resized = np.clip(aug, 0, 255).astype(np.uint8)

        _, x_f32 = preprocess_gray_64(resized)
        tgt_box = np.array(box if box is not None else (0.5, 0.5, 0.0, 0.0), dtype=np.float32)
        return torch.from_numpy(x_f32), torch.tensor(cls_id, dtype=torch.long), torch.from_numpy(tgt_box)


def _mean_iou(pred_box: torch.Tensor, tgt_box: torch.Tensor, mask: torch.Tensor) -> float:
    valid = mask > 0.5
    if int(valid.sum().item()) == 0:
        return 0.0
    pb = pred_box[valid]
    tb = tgt_box[valid]
    px1, py1 = pb[:, 0] - pb[:, 2] / 2, pb[:, 1] - pb[:, 3] / 2
    px2, py2 = pb[:, 0] + pb[:, 2] / 2, pb[:, 1] + pb[:, 3] / 2
    tx1, ty1 = tb[:, 0] - tb[:, 2] / 2, tb[:, 1] - tb[:, 3] / 2
    tx2, ty2 = tb[:, 0] + tb[:, 2] / 2, tb[:, 1] + tb[:, 3] / 2
    inter = torch.clamp(torch.min(px2, tx2) - torch.max(px1, tx1), min=0.0) * \
            torch.clamp(torch.min(py2, ty2) - torch.max(py1, ty1), min=0.0)
    area_p = torch.clamp(px2 - px1, min=0.0) * torch.clamp(py2 - py1, min=0.0)
    area_t = torch.clamp(tx2 - tx1, min=0.0) * torch.clamp(ty2 - ty1, min=0.0)
    iou = inter / torch.clamp(area_p + area_t - inter, min=1e-6)
    return float(iou.mean().item())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 64x64 RPS detector on captured custom dataset.")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--box-weight", type=float, default=0.6)
    args = ap.parse_args()

    train_records, val_records = _collect_custom_splits()
    if not train_records or not val_records:
        raise RuntimeError(f"Custom dataset missing under {CUSTOM_DIR}. Run capture_rps.py first.")

    counts: Dict[int, int] = {c: 0 for c in range(len(CLASSES))}
    for _, c, _ in train_records:
        counts[c] += 1
    print(f"Train samples: {len(train_records)} ({counts}), Val samples: {len(val_records)}", flush=True)

    train_ds = RpsCustomDataset(train_records, augment=True)
    val_ds = RpsCustomDataset(val_records, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}", flush=True)
    active_cls = [c for c, n in counts.items() if n > 0]
    total_eff = sum(counts[c] for c in active_cls)
    cls_weights = torch.tensor(
        [total_eff / (max(1, len(active_cls)) * max(1, counts[c])) if counts[c] > 0 else 0.0 for c in range(len(CLASSES))],
        dtype=torch.float32,
        device=device,
    )

    model = RpsDetectorNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y_cls, y_box in train_loader:
            x, y_cls, y_box = x.to(device), y_cls.to(device), y_box.to(device)
            pred = model(x)
            loss_cls = F.cross_entropy(pred[:, :4], y_cls, weight=cls_weights, label_smoothing=0.05)
            mask = (y_cls > 0).float().unsqueeze(1)
            loss_box = F.smooth_l1_loss(pred[:, 4:] * mask, (y_box * BOX_SCALE) * mask)
            loss = loss_cls + args.box_weight * loss_box
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(x)
        sched.step()
        tr_loss /= len(train_ds)

        model.eval()
        correct = 0
        total = 0
        iou_sum = 0.0
        iou_batches = 0
        with torch.no_grad():
            for x, y_cls, y_box in val_loader:
                x, y_cls, y_box = x.to(device), y_cls.to(device), y_box.to(device)
                pred = model(x)
                correct += int((pred[:, :4].argmax(dim=1) == y_cls).sum().item())
                total += len(x)
                mask = (y_cls > 0).float()
                if mask.sum() > 0:
                    iou_sum += _mean_iou(torch.clamp(pred[:, 4:] / BOX_SCALE, 0.0, 1.0), y_box, mask)
                    iou_batches += 1

        val_acc = correct / max(1, total)
        val_iou = iou_sum / max(1, iou_batches)
        score = val_acc + 0.3 * val_iou
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={tr_loss:.4f} | val_acc={val_acc*100:.1f}% | val_iou={val_iou:.3f}", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    ckpt_path = ROOT / "rps_best.pt"
    torch.save(best_state, ckpt_path)

    onnx_path = ROOT / "rps.onnx"
    export_fused_onnx(model, str(onnx_path))

    calib_list = [val_ds[i][0].numpy() for i in range(min(100, len(val_ds)))]
    train_eval_ds = RpsCustomDataset(train_records, augment=False)
    step = max(1, len(train_eval_ds) // 100)
    for i in range(0, len(train_eval_ds), step):
        if len(calib_list) >= 200:
            break
        calib_list.append(train_eval_ds[i][0].numpy())
    calib = np.stack(calib_list, axis=0).astype(np.float32)
    calib_path = ROOT / "calib_rps.npy"
    np.save(calib_path, calib)

    print(f"[DONE] Saved checkpoint={ckpt_path.name}, ONNX={onnx_path.name} ({onnx_path.stat().st_size} B), calib={calib_path.name} {calib.shape}")


if __name__ == "__main__":
    main()
