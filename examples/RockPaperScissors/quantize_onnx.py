"""Static INT8 QDQ quantization of rps.onnx via ONNX Runtime and validation comparison."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import onnx
from onnx import version_converter
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from model import BOX_SCALE
from train_rps import RpsCustomDataset, _collect_custom_splits, _mean_iou


ROOT = Path(__file__).resolve().parent


class NumpyCalibReader(CalibrationDataReader):
    def __init__(self, samples: np.ndarray, input_name: str = "input"):
        self.samples = samples.astype(np.float32)
        self.input_name = input_name
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.samples):
            return None
        batch = self.samples[self.idx:self.idx + 1]
        self.idx += 1
        return {self.input_name: batch}


def _eval_ort(onnx_path: Path, val_ds: RpsCustomDataset):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    preds = []
    ys_cls = []
    ys_box = []
    t0 = time.perf_counter()
    for x, yc, yb in val_ds:
        out = sess.run(None, {in_name: x.numpy()[None, ...]})[0][0]
        preds.append(out)
        ys_cls.append(int(yc))
        ys_box.append(yb.numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(val_ds))

    pred_t = torch.from_numpy(np.stack(preds, axis=0))
    cls_t = torch.tensor(ys_cls, dtype=torch.long)
    box_t = torch.from_numpy(np.stack(ys_box, axis=0))
    acc = float((pred_t[:, :4].argmax(dim=1) == cls_t).float().mean().item())
    iou = _mean_iou(torch.clamp(pred_t[:, 4:] / BOX_SCALE, 0.0, 1.0), box_t, (cls_t > 0).float())
    return pred_t.numpy(), acc, iou, elapsed_ms


def main() -> None:
    fp32_onnx = ROOT / "rps.onnx"
    prep_onnx = ROOT / "rps_prep.onnx"
    int8_onnx = ROOT / "rps_int8.onnx"
    calib_path = ROOT / "calib_rps.npy"

    calib = np.load(str(calib_path)).astype(np.float32)
    quant_pre_process(str(fp32_onnx), str(prep_onnx))
    m13 = version_converter.convert_version(onnx.load(str(prep_onnx)), 13)
    onnx.save(m13, str(prep_onnx))

    quantize_static(
        model_input=str(prep_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=NumpyCalibReader(calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )
    if prep_onnx.exists():
        prep_onnx.unlink()

    _, val_records = _collect_custom_splits()
    val_ds = RpsCustomDataset(val_records, augment=False)

    p_fp32, acc_f, iou_f, ms_f = _eval_ort(fp32_onnx, val_ds)
    p_i8, acc_q, iou_q, ms_q = _eval_ort(int8_onnx, val_ds)

    max_diff = float(np.max(np.abs(p_fp32 - p_i8)))
    mean_diff = float(np.mean(np.abs(p_fp32 - p_i8)))
    print(f"FP32 ONNX ({fp32_onnx.name}, {fp32_onnx.stat().st_size} B): val_acc={acc_f*100:.1f}%, val_iou={iou_f:.3f}, {ms_f:.2f} ms/img (CPU)")
    print(f"INT8 QDQ  ({int8_onnx.name}, {int8_onnx.stat().st_size} B): val_acc={acc_q*100:.1f}%, val_iou={iou_q:.3f}, {ms_q:.2f} ms/img (CPU)")
    print(f"Output diff FP32 vs INT8: mean={mean_diff:.4f}, max={max_diff:.4f}")


if __name__ == "__main__":
    main()
