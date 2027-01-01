# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""SqueezeNet 1.0 INT8 ImageNet-1k demo (Tang Primer 20K DDR3 FPGA or ORT CPU)."""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
DEFAULT_ONNX = REPO_ROOT / "tests" / "onnx" / ".cache" / "squeezenet1.0-12-int8.onnx"
DEFAULT_LABELS = ROOT / "imagenet_classes.txt"

CMD_CSR_WRITE = 0x43
CMD_MEM_WRITE = 0x57
CMD_READ_LOGITS = 0x52
CMD_VERSION = 0x56

IMG_SIZE = 224
# Standard Caffe/ONNX SqueezeNet 1.0 channel means (0..255 scale).
MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)
MEAN_RGB = MEAN_BGR[::-1]


def load_labels(path: Path = DEFAULT_LABELS) -> List[str]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 1000:
        raise ValueError(f"Expected 1000 ImageNet labels in {path}, got {len(lines)}")
    return lines


def preprocess_imagenet(
    image: Image.Image,
    channel_order: str = "BGR",
    center_crop: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts a PIL image to (hwc_f32, nchw_f32) normalized for SqueezeNet 1.0."""
    img = image.convert("RGB")
    if center_crop:
        w, h = img.size
        short = min(w, h)
        scale = 256.0 / short
        new_w, new_h = max(IMG_SIZE, int(round(w * scale))), max(IMG_SIZE, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.BILINEAR)
        left = (new_w - IMG_SIZE) // 2
        top = (new_h - IMG_SIZE) // 2
        img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))
    else:
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    arr = np.asarray(img, dtype=np.float32)  # HWC, RGB, 0..255
    if channel_order.upper() == "BGR":
        arr = arr[..., ::-1] - MEAN_BGR
    else:
        arr = arr - MEAN_RGB
    hwc = np.ascontiguousarray(arr, dtype=np.float32)
    nchw = np.ascontiguousarray(np.transpose(hwc, (2, 0, 1))[None, ...], dtype=np.float32)
    return hwc, nchw


def softmax(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float32) - float(np.max(x))
    e = np.exp(z)
    return e / float(np.sum(e))


def topk_dict(probs: np.ndarray, labels: List[str], k: int = 5) -> Dict[str, float]:
    idx = np.argsort(probs)[::-1][:k]
    return {labels[int(i)]: float(probs[int(i)]) for i in idx}


def _resolve_input_scale(bundle_dir: Path, cfg: dict) -> float:
    cfg_scale = float(cfg.get("io", {}).get("input", {}).get("scale", 1.0))
    if cfg_scale > 0.0 and abs(cfg_scale - 1.0) > 1e-12:
        return cfg_scale
    params_files = sorted(bundle_dir.glob("*.params.json"))
    if params_files:
        params = json.loads(params_files[0].read_text(encoding="utf-8"))
        ps = params.get("input_scale")
        if ps is not None and float(ps) > 0.0:
            return float(ps)
    return 1.0


class FpgaUartClient:
    """Persistent UART link matching SpinalML config.json (single model.bin upload)."""

    def __init__(
        self,
        bundle_dir: Path,
        port: str,
        baud_override: Optional[int] = None,
        input_zp: int = 0,
        timeout_s: float = 30.0,
        raw_logits_addr: Optional[int] = None,
    ):
        import serial  # type: ignore

        cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
        mem = cfg["memory"]
        self.img_base = int(mem["img_base_addr"], 16)
        self.weight_base = int(mem["weight_base_addr"], 16)
        self.axi_bytes = max(1, int(mem.get("axi_data_bits", 128)) // 8)
        self.out_count = int(cfg["io"]["output"]["bytes"])
        self.out_scale = float(cfg["io"]["output"]["scale"])
        self.in_scale = _resolve_input_scale(bundle_dir, cfg)
        self.in_zp = int(input_zp)
        self.baud = int(baud_override if baud_override is not None else cfg["uart"]["baudrate"])
        blob_name = cfg["artifacts"].get("model") or cfg["artifacts"]["weights"]
        model_blob = (bundle_dir / blob_name).read_bytes()
        self.raw_logits_addr: Optional[int] = None
        if raw_logits_addr is not None:
            self.raw_logits_addr = int(raw_logits_addr)

        self.ser = serial.Serial(port=port, baudrate=self.baud, timeout=timeout_s, write_timeout=timeout_s)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        self.ser.write(bytes([CMD_VERSION]))
        self.ser.flush()
        ver = self.ser.read(1)
        if len(ver) != 1 or ver[0] != 0x01:
            self.ser.close()
            raise ConnectionError(f"FPGA did not answer protocol v1 on {port} @ {self.baud}")

        print(
            f"[FPGA] Connected on {port} @ {self.baud} baud "
            f"(in_scale={self.in_scale:.6g}, in_zp={self.in_zp}, out_scale={self.out_scale:.6g})"
        )
        print(f"[FPGA] Uploading {blob_name} ({len(model_blob):,} B) to 0x{self.weight_base:08X}...")
        t0 = time.perf_counter()
        self._write_mem(self.weight_base, model_blob)
        print(f"[FPGA] Model uploaded in {time.perf_counter() - t0:.2f}s. Ready.")

    def _write_mem(self, addr: int, data: bytes) -> None:
        if self.axi_bytes > 1 and (len(data) % self.axi_bytes) != 0:
            data = data + (b"\x00" * (self.axi_bytes - (len(data) % self.axi_bytes)))
        pkt = bytes([CMD_MEM_WRITE]) + struct.pack("<II", addr, len(data)) + data
        total = len(pkt)
        show_progress = total > 65536
        chunk = 4096
        for i in range(0, total, chunk):
            self.ser.write(pkt[i : i + chunk])
            if show_progress and ((i // chunk) % 32 == 0 or i + chunk >= total):
                pct = min(100, int(100 * (i + chunk) / total))
                print(f"\r[FPGA] Uploading: {pct:3d}%", end="", flush=True)
        if show_progress:
            print()
        self.ser.flush()

    def quantize_input(self, hwc_f32: np.ndarray) -> np.ndarray:
        q = np.rint(hwc_f32 / self.in_scale) + self.in_zp
        return np.clip(q, -128, 127).astype(np.int8)

    def _read_ddr_bytes(self, addr: int, nbytes: int) -> bytes:
        aligned = addr & ~0xF
        skip = addr - aligned
        n_beats = (skip + nbytes + 15) // 16
        buf = bytearray()
        for i in range(n_beats):
            self.ser.write(bytes([0x44]) + struct.pack("<I", aligned + i * 16))
            self.ser.flush()
            beat = self.ser.read(16)
            if len(beat) != 16:
                raise TimeoutError(f"Short DDR3 read at 0x{aligned + i * 16:08X}: got {len(beat)} B")
            buf.extend(beat)
        return bytes(buf[skip : skip + nbytes])

    def infer(self, hwc_f32: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Returns (logits_or_scores, upload_ms, compute_and_read_ms)."""
        img_i8 = self.quantize_input(hwc_f32)
        t0 = time.perf_counter()
        self._write_mem(self.img_base, img_i8.tobytes())
        t1 = time.perf_counter()

        cmds = bytearray()
        for csr_addr, val in ((0x08, self.img_base), (0x0C, self.weight_base), (0x00, 0x01)):
            cmds.extend(bytes([CMD_CSR_WRITE]) + struct.pack("<II", csr_addr, val))
        cmds.append(CMD_READ_LOGITS)
        self.ser.write(cmds)
        self.ser.flush()

        raw = self.ser.read(self.out_count)
        if len(raw) != self.out_count:
            raise TimeoutError(f"Expected {self.out_count} output bytes, got {len(raw)}")
        if self.raw_logits_addr is not None:
            raw_pre = self._read_ddr_bytes(self.raw_logits_addr, self.out_count)
            logits = np.frombuffer(raw_pre, dtype=np.int8).astype(np.float32) * self.out_scale
        else:
            logits = np.frombuffer(raw, dtype=np.int8).astype(np.float32) * self.out_scale
        t2 = time.perf_counter()
        return logits, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def close(self) -> None:
        if self.ser.is_open:
            self.ser.close()


class OnnxCpuRunner:
    def __init__(self, onnx_path: Path):
        import onnxruntime as ort  # type: ignore

        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def infer(self, nchw_f32: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        out = self.sess.run(None, {self.in_name: nchw_f32})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        probs = np.asarray(out, dtype=np.float32).reshape(-1)
        if not np.isclose(float(probs.sum()), 1.0, atol=1e-2):
            probs = softmax(probs)
        return probs, dt_ms


def run_cli_image(
    image_path: Path,
    fpga: Optional[FpgaUartClient],
    ort_runner: Optional[OnnxCpuRunner],
    labels: List[str],
    channel_order: str,
) -> None:
    img = Image.open(image_path)
    hwc, nchw = preprocess_imagenet(img, channel_order=channel_order)
    print(f"\nImage: {image_path} ({channel_order}, 224x224)")

    if fpga is not None:
        logits, up_ms, run_ms = fpga.infer(hwc)
        probs = softmax(logits)
        print(f"\n[FPGA] upload={up_ms:.1f} ms | infer+read={run_ms:.1f} ms | total={up_ms + run_ms:.1f} ms")
        print(f"       logits range: [{logits.min():.2f}, {logits.max():.2f}]")
        for label, score in topk_dict(probs, labels, 5).items():
            print(f"  {score * 100:5.1f}%  {label}")

    if ort_runner is not None:
        probs_ref, cpu_ms = ort_runner.infer(nchw)
        print(f"\n[ORT CPU] infer={cpu_ms:.1f} ms")
        for label, score in topk_dict(probs_ref, labels, 5).items():
            print(f"  {score * 100:5.1f}%  {label}")


def launch_gradio(
    fpga: Optional[FpgaUartClient],
    ort_runner: Optional[OnnxCpuRunner],
    labels: List[str],
    channel_order: str,
    port: int,
    share: bool,
) -> None:
    import gradio as gr  # type: ignore

    mode = "Tang Primer 20K DDR3 FPGA" if fpga is not None else "CPU only (ONNX Runtime)"

    def predict(image: Optional[Image.Image]):
        if image is None:
            return {}, {}, "Upload an image to run inference."
        hwc, nchw = preprocess_imagenet(image, channel_order=channel_order)
        notes: List[str] = []
        fpga_top: Dict[str, float] = {}
        cpu_top: Dict[str, float] = {}

        if fpga is not None:
            logits, up_ms, run_ms = fpga.infer(hwc)
            fpga_top = topk_dict(softmax(logits), labels, 5)
            notes.append(
                f"FPGA: upload {up_ms:.0f} ms | infer+read {run_ms:.0f} ms | total {up_ms + run_ms:.0f} ms"
            )
        if ort_runner is not None:
            probs_ref, cpu_ms = ort_runner.infer(nchw)
            cpu_top = topk_dict(probs_ref, labels, 5)
            notes.append(f"ORT CPU: {cpu_ms:.1f} ms")

        return (fpga_top if fpga is not None else cpu_top), cpu_top, "  ·  ".join(notes)

    with gr.Blocks(title="SqueezeNet 1.0 INT8 — spinalML") as demo:
        gr.Markdown(
            f"# SqueezeNet 1.0 INT8 — ImageNet-1k\n"
            f"Backend: **{mode}** · Input: `224×224 {channel_order} I8` · Output: `1,000 classes`"
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Upload image")
                btn = gr.Button("Classify", variant="primary")
            with gr.Column(scale=1):
                primary_label = "FPGA Top-5" if fpga is not None else "ORT CPU Top-5"
                out_main = gr.Label(num_top_classes=5, label=primary_label)
                out_cpu = gr.Label(
                    num_top_classes=5,
                    label="ONNX Runtime CPU Top-5 (reference)",
                    visible=(fpga is not None and ort_runner is not None),
                )
                status = gr.Textbox(label="Latency", interactive=False)

        btn.click(predict, inputs=inp, outputs=[out_main, out_cpu, status])

    demo.launch(server_port=port, share=share)


def main() -> int:
    ap = argparse.ArgumentParser(description="SqueezeNet 1.0 INT8 FPGA/CPU demo (spinalML)")
    ap.add_argument("--bundle", type=Path, default=ROOT, help="Directory with config.json & model.bin")
    ap.add_argument("--fpga", type=str, default=None, help="Serial port (e.g. COM4). Omit for CPU-only mode.")
    ap.add_argument("--baud", type=int, default=None, help="Override UART baudrate from config.json")
    ap.add_argument("--input-zp", type=int, default=0, help="Input zero-point offset before I8 clipping")
    ap.add_argument(
        "--raw-logits-addr",
        type=str,
        default="0x0442AE70",
        help="DDR3 address of pre-softmax pool10_1 logits (pass 'none' to use hardware softmax 'R' bytes)",
    )
    ap.add_argument("--channel-order", choices=("BGR", "RGB"), default="BGR", help="Input channel order")
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX, help="Optional ONNX model for CPU reference")
    ap.add_argument("--no-ort", action="store_true", help="Disable ONNX Runtime CPU reference")
    ap.add_argument("--image", type=Path, default=None, help="Run a single image in CLI mode (no Gradio)")
    ap.add_argument("--port", type=int, default=7860, help="Gradio server port")
    ap.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    args = ap.parse_args()

    labels = load_labels(DEFAULT_LABELS)
    fpga: Optional[FpgaUartClient] = None
    ort_runner: Optional[OnnxCpuRunner] = None

    try:
        if args.fpga:
            raw_addr = None if args.raw_logits_addr.lower() == "none" else int(args.raw_logits_addr, 0)
            fpga = FpgaUartClient(
                args.bundle,
                args.fpga,
                baud_override=args.baud,
                input_zp=args.input_zp,
                raw_logits_addr=raw_addr,
            )
        if not args.no_ort and args.onnx.exists():
            ort_runner = OnnxCpuRunner(args.onnx)
        elif not args.no_ort and fpga is None:
            raise FileNotFoundError(f"ONNX model not found at {args.onnx}. Pass --onnx or --fpga <COMx>.")

        if args.image is not None:
            run_cli_image(args.image, fpga, ort_runner, labels, args.channel_order)
        else:
            launch_gradio(fpga, ort_runner, labels, args.channel_order, args.port, args.share)
    finally:
        if fpga is not None:
            fpga.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
