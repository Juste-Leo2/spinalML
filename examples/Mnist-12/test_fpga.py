#!/usr/bin/env python3
# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""
On-board Tang Primer 20K DDR3 verification script & Gradio demo for examples/Mnist-12/mnist-12.onnx.

Reads the generated bundle in `out/mnist12/` (config.json, weights.bin,
mnist-12.params.json, mnist-12.weights_raw.bin), uploads weights.bin once over UART
(51.3 KiB, ~4.5 s at 115200 baud), and compares the 10 int8 logits bit-exactly
against a NumPy INT8 replica.

Usage:
  .\\.venv\\Scripts\\python.exe examples\\Mnist-12\\test_fpga.py --check-only
  .\\.venv\\Scripts\\python.exe examples\\Mnist-12\\test_fpga.py --port COM8 --repeat 5
  .\\.venv\\Scripts\\python.exe examples\\Mnist-12\\test_fpga.py --ui --port COM8
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path
import numpy as np

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

CMD_CSR_WRITE = 0x43    # 'C'
CMD_MEM_WRITE = 0x57    # 'W'
CMD_READ_LOGITS = 0x52  # 'R'
CMD_STATUS = 0x53       # 'S'
CMD_VERSION = 0x56      # 'V'

STATUS_BIT_ACC_DONE = 2
STATUS_BIT_ACC_BUSY = 1

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = REPO_ROOT / "out" / "mnist12"
NUM_CLASSES = 10

_WEIGHTS_LOADED_PORT = None
_BUNDLE_STATE = {}

CUSTOM_CSS = """
footer { display: none !important; }
"""


def rne_shift_array(x: np.ndarray, shift: int) -> np.ndarray:
    """Bit-exact vectorized replica of PostQuantMath.runtimeShiftRound (RNE)."""
    if shift <= 0:
        return x.astype(np.int64)
    x64 = x.astype(np.int64)
    floor_div = x64 >> shift
    rem = x64 - (floor_div << shift)
    half = 1 << (shift - 1)
    inc = (rem > half) | ((rem == half) & ((floor_div & 1) != 0))
    return floor_div + inc.astype(np.int64)


def clamp_i8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -128, 127).astype(np.int32)


def softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def load_bundle(bundle_dir: Path):
    cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    weights_bin = (bundle_dir / cfg["artifacts"]["weights"]).read_bytes()
    params_meta = json.loads((bundle_dir / "mnist-12.params.json").read_text(encoding="utf-8"))
    raw = (bundle_dir / params_meta["weights_raw"]).read_bytes()

    layers = {}
    for lm in params_meta["layers"]:
        idx = int(lm["layer_idx"])
        w = np.frombuffer(raw, dtype="<i1", count=lm["w_len"], offset=lm["w_off"]).copy()
        b = np.frombuffer(raw, dtype="<i4", count=lm["b_len"], offset=lm["b_off"]).copy()
        m = np.frombuffer(raw, dtype="<i4", count=lm["m_len"], offset=lm["m_off"]).copy()
        layers[idx] = {
            "w": w,
            "b": b,
            "m": m,
            "shift": int(lm["shift"]),
            "out_scale": float(lm["out_scale"]),
        }
    return cfg, params_meta, layers, weights_bin


def conv2d_same_i8(
    x_hwc: np.ndarray,
    w_o_kh_kw_i: np.ndarray,
    b: np.ndarray,
    m: np.ndarray,
    shift: int,
    pad: int,
) -> np.ndarray:
    h, w, _ = x_hwc.shape
    c_out, kh, kw, _ = w_o_kh_kw_i.shape
    h_out = h + 2 * pad - kh + 1
    w_out = w + 2 * pad - kw + 1
    x_pad = np.pad(x_hwc, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0).astype(np.int64)
    w64 = w_o_kh_kw_i.astype(np.int64)
    out = np.zeros((h_out, w_out, c_out), dtype=np.int32)
    for yo in range(h_out):
        for xo in range(w_out):
            patch = x_pad[yo:yo + kh, xo:xo + kw, :]
            acc = np.tensordot(patch, w64, axes=([0, 1, 2], [1, 2, 3])) + b.astype(np.int64)
            out[yo, xo] = clamp_i8(rne_shift_array(acc * m.astype(np.int64), shift))
    return out


def maxpool2d(x_hwc: np.ndarray, k: int, s: int) -> np.ndarray:
    h, w, c = x_hwc.shape
    h_out = (h - k) // s + 1
    w_out = (w - k) // s + 1
    out = np.zeros((h_out, w_out, c), dtype=x_hwc.dtype)
    for yo in range(h_out):
        for xo in range(w_out):
            out[yo, xo] = x_hwc[yo * s:yo * s + k, xo * s:xo * s + k].max(axis=(0, 1))
    return out


def numpy_forward(x_hwc_i8: np.ndarray, layers: dict) -> np.ndarray:
    # Matches generated Model.scala:
    # Conv(8,5,pad=2) -> ReLU -> MaxPool(2,2) -> Conv(16,5,pad=2) -> ReLU -> MaxPool(3,3) -> Flatten -> Linear(10)
    l0 = layers[0]
    y = conv2d_same_i8(x_hwc_i8, l0["w"].reshape(8, 5, 5, 1), l0["b"], l0["m"], l0["shift"], pad=2)
    y = np.maximum(y, 0)
    y = maxpool2d(y, k=2, s=2)

    l3 = layers[3]
    y = conv2d_same_i8(y, l3["w"].reshape(16, 5, 5, 8), l3["b"], l3["m"], l3["shift"], pad=2)
    y = np.maximum(y, 0)
    y = maxpool2d(y, k=3, s=3)

    flat = y.reshape(-1).astype(np.int64)
    l7 = layers[7]
    acc = l7["w"].reshape(10, 256).astype(np.int64) @ flat + l7["b"].astype(np.int64)
    return clamp_i8(rne_shift_array(acc * l7["m"].astype(np.int64), l7["shift"]))


def preprocess_canvas_image(image_input, input_scale: float):
    """Convert a Gradio Sketchpad image into quantized INT8 [28, 28, 1] matching MNIST-12."""
    if not HAS_PIL or image_input is None:
        return None

    if isinstance(image_input, dict):
        img_arr = image_input.get("composite", image_input.get("background"))
    else:
        img_arr = image_input
    if img_arr is None:
        return None

    if isinstance(img_arr, np.ndarray):
        if img_arr.ndim == 3:
            if img_arr.shape[2] == 4:
                alpha = img_arr[:, :, 3]
                if np.max(alpha) > 0 and np.min(alpha) < 255:
                    pil_img = Image.fromarray(alpha)
                else:
                    pil_img = Image.fromarray(img_arr[:, :, :3]).convert("L")
            else:
                pil_img = Image.fromarray(img_arr).convert("L")
        else:
            pil_img = Image.fromarray(img_arr)
    else:
        pil_img = image_input.convert("L")

    arr = np.array(pil_img, dtype=np.float32)
    # Invert if drawn dark-on-light (MNIST is white digit on black background)
    if np.mean(arr) > 127:
        arr = 255.0 - arr
    if np.max(arr) < 20:
        return None

    binary = (arr > 40).astype(np.uint8)
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    if not np.any(rows) or not np.any(cols):
        return None

    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    crop = arr[ymin:ymax + 1, xmin:xmax + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    crop_pil = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas_f = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas_f[y_off:y_off + new_h, x_off:x_off + new_w] = np.array(crop_pil, dtype=np.float32) / 255.0

    # Quantize normalized [0.0, 1.0] pixels using the bundle input_scale
    in_scale = max(float(input_scale), 1e-6)
    canvas_i8 = np.clip(np.rint(canvas_f / in_scale), -128, 127).astype(np.int8)
    return canvas_i8[:, :, None]


def uart_write_mem(ser, addr: int, data: bytes, show_progress: bool = False):
    assert len(data) % 16 == 0, f"Length must be multiple of 16 bytes for 128-bit AXI, got {len(data)}"
    header = bytes([CMD_MEM_WRITE]) + struct.pack("<II", addr, len(data))
    ser.write(header)
    ser.flush()

    chunk = 256
    t0 = time.monotonic()
    total = len(data)
    for i in range(0, total, chunk):
        ser.write(data[i:i + chunk])
        ser.flush()
        time.sleep(0.001)
        if show_progress and ((i // chunk) % 32 == 0 or i + chunk >= total):
            done = min(i + chunk, total)
            elapsed = max(time.monotonic() - t0, 1e-3)
            rate = done / elapsed / 1024.0
            pct = 100.0 * done / total
            print(f"\r  Upload weights.bin: {done}/{total} B ({pct:5.1f}%) - {rate:.1f} KiB/s", end="", flush=True)
    if show_progress:
        print(f" ({time.monotonic() - t0:.1f} s)")


def uart_write_csr(ser, addr: int, val: int):
    ser.write(bytes([CMD_CSR_WRITE]) + struct.pack("<II", addr, val))
    ser.flush()
    time.sleep(0.002)


def uart_get_status(ser) -> int:
    ser.write(bytes([CMD_STATUS]))
    ser.flush()
    b = ser.read(1)
    if len(b) != 1:
        raise TimeoutError("Timed out reading UART status byte")
    return b[0]


def run_fpga_once(ser, img_i8: np.ndarray, img_base: int, weight_base: int, out_count: int):
    raw_in = img_i8.astype(np.int8).tobytes()
    assert len(raw_in) % 16 == 0, f"Input length {len(raw_in)} not 16-byte aligned"
    uart_write_mem(ser, img_base, raw_in, show_progress=False)

    uart_write_csr(ser, 0x08, img_base)
    uart_write_csr(ser, 0x0C, weight_base)
    t0 = time.monotonic()
    uart_write_csr(ser, 0x00, 1)

    deadline = t0 + 10.0
    while time.monotonic() < deadline:
        st = uart_get_status(ser)
        done = bool((st >> STATUS_BIT_ACC_DONE) & 1)
        busy = bool((st >> STATUS_BIT_ACC_BUSY) & 1)
        out_valid = bool((st >> 3) & 1)
        if done or out_valid or (not busy and time.monotonic() - t0 > 0.02):
            break
        time.sleep(0.005)
    infer_ms = (time.monotonic() - t0) * 1000.0

    ser.write(bytes([CMD_READ_LOGITS]))
    ser.flush()
    got_raw = ser.read(out_count)
    if len(got_raw) != out_count:
        raise TimeoutError(f"Expected {out_count} output bytes, got {len(got_raw)}")
    return np.frombuffer(got_raw, dtype=np.int8).astype(np.int32), infer_ms


def init_fpga_link(port_name: str) -> str:
    global _WEIGHTS_LOADED_PORT
    if not HAS_SERIAL:
        return "pyserial not installed."
    baud = _BUNDLE_STATE["baud"]
    weight_base = _BUNDLE_STATE["weight_base"]
    weights_bin = _BUNDLE_STATE["weights_bin"]
    try:
        with serial.Serial(port=port_name, baudrate=baud, timeout=2.0, write_timeout=2.0) as ser:
            time.sleep(0.2)
            ser.reset_input_buffer()
            ser.write(bytes([CMD_VERSION]))
            ser.flush()
            resp = ser.read(1)
            if len(resp) != 1 or resp[0] != 0x01:
                return f"UNEXPECTED: Ping returned 0x{resp.hex() if resp else 'TIMEOUT'} (expected 0x01)"
            t0 = time.monotonic()
            uart_write_mem(ser, weight_base, weights_bin, show_progress=False)
            dt = time.monotonic() - t0
            _WEIGHTS_LOADED_PORT = port_name
            return f"Connected on {port_name} (proto v1) | Uploaded weights.bin ({len(weights_bin)} B in {dt:.1f} s)"
    except Exception as exc:
        return f"Offline ({exc})"


def classify_digit(image_input, port_name: str):
    global _WEIGHTS_LOADED_PORT
    empty_dist = {str(i): 0.0 for i in range(NUM_CLASSES)}
    in_scale = _BUNDLE_STATE["in_scale"]
    out_scale = _BUNDLE_STATE["out_scale"]
    layers = _BUNDLE_STATE["layers"]

    img_i8 = preprocess_canvas_image(image_input, in_scale)
    if img_i8 is None:
        return empty_dist, "Awaiting input...", empty_dist, "Awaiting input..."

    t0_sw = time.perf_counter()
    sw_q = numpy_forward(img_i8, layers)
    sw_ms = (time.perf_counter() - t0_sw) * 1000.0
    sw_probs = softmax(sw_q.astype(np.float64) * out_scale)
    sw_pred = int(np.argmax(sw_probs))
    sw_dict = {str(i): float(sw_probs[i]) for i in range(NUM_CLASSES)}
    sw_info = f"Class {sw_pred} ({sw_probs[sw_pred] * 100:.1f}%) | {sw_ms:.1f} ms | q={sw_q.tolist()}"

    if not HAS_SERIAL:
        return empty_dist, "pyserial not installed", sw_dict, sw_info

    try:
        t0_hw = time.perf_counter()
        uploaded = False
        with serial.Serial(port=port_name, baudrate=_BUNDLE_STATE["baud"], timeout=2.0, write_timeout=2.0) as ser:
            ser.reset_input_buffer()
            if _WEIGHTS_LOADED_PORT != port_name:
                uart_write_mem(ser, _BUNDLE_STATE["weight_base"], _BUNDLE_STATE["weights_bin"], show_progress=False)
                _WEIGHTS_LOADED_PORT = port_name
                uploaded = True
            hw_q, _infer_ms = run_fpga_once(
                ser,
                img_i8,
                _BUNDLE_STATE["img_base"],
                _BUNDLE_STATE["weight_base"],
                _BUNDLE_STATE["out_count"],
            )
        hw_ms = (time.perf_counter() - t0_hw) * 1000.0
        hw_probs = softmax(hw_q.astype(np.float64) * out_scale)
        hw_pred = int(np.argmax(hw_probs))
        hw_dict = {str(i): float(hw_probs[i]) for i in range(NUM_CLASSES)}
        diff = int(np.max(np.abs(hw_q - sw_q)))
        tag = " [Weights Auto-Loaded]" if uploaded else ""
        hw_info = f"Class {hw_pred} ({hw_probs[hw_pred] * 100:.1f}%) | RTT {hw_ms:.1f} ms | max_diff={diff}{tag}"
    except Exception as exc:
        hw_dict = empty_dist
        hw_info = f"FPGA Offline ({exc})"

    return hw_dict, hw_info, sw_dict, sw_info


def launch_gradio_ui(default_port: str, share: bool = False):
    try:
        import gradio as gr
    except ImportError:
        print("[ERROR] Gradio is required. Run inside .venv (gradio is already installed there).", file=sys.stderr)
        sys.exit(1)

    with gr.Blocks(title="SpinalML Tang Primer 20K MNIST-12 (ONNX) Demo") as demo:
        gr.Markdown("# SpinalML: MNIST-12 (ONNX) Hardware vs Software Inference")
        gr.Markdown(
            "Draw a digit from **0 to 9** on the canvas. "
            "Runs the ONNX Model Zoo `mnist-12.onnx` model on the **physical Tang Primer 20K FPGA** "
            "and compares its 10 INT8 logits live against the **NumPy reference**."
        )

        with gr.Row():
            with gr.Column(scale=4):
                canvas = gr.Sketchpad(
                    label="Digit Canvas (280x280)",
                    type="numpy",
                    image_mode="L",
                    canvas_size=(280, 280),
                    brush=gr.Brush(colors=["#000000"], color_mode="fixed", default_size=14),
                )
                gr.Markdown("#### FPGA Hardware Link")
                with gr.Row():
                    port_input = gr.Textbox(label="UART Port", value=default_port, scale=1)
                    init_btn = gr.Button("Connect & Load Weights", variant="primary", scale=1)

            with gr.Column(scale=7):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Tang Primer 20K (Physical FPGA)")
                        hw_label = gr.Label(label="FPGA Confidence Scores", num_top_classes=3)
                        hw_info = gr.Textbox(label="Hardware Telemetry", interactive=False)
                    with gr.Column(scale=1):
                        gr.Markdown("### NumPy Reference (INT8 Golden)")
                        sw_label = gr.Label(label="Software Confidence Scores", num_top_classes=3)
                        sw_info = gr.Textbox(label="Software Telemetry", interactive=False)
                conn_status = gr.Textbox(label="Link Status", interactive=False)

        gr.Markdown(
            "<div style='text-align: center; color: #6b7280; font-size: 0.8rem; margin-top: 1.5rem;'>"
            "Imported from ONNX Model Zoo (mnist-12.onnx) via spinalML CLI ONNX bridge"
            "</div>"
        )

        canvas.change(
            fn=classify_digit,
            inputs=[canvas, port_input],
            outputs=[hw_label, hw_info, sw_label, sw_info],
        )
        init_btn.click(fn=init_fpga_link, inputs=[port_input], outputs=[conn_status])

    demo.launch(server_name="127.0.0.1", server_port=7860, share=share, css=CUSTOM_CSS)


def main():
    default_port = "COM8" if sys.platform == "win32" else "/dev/ttyUSB0"
    ap = argparse.ArgumentParser(description="Verify mnist-12 (ONNX) on Tang Primer 20K DDR3 vs NumPy INT8 replica")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Bundle directory (default: out/mnist12)")
    ap.add_argument("--port", default=default_port, help=f"Serial port (default: {default_port})")
    ap.add_argument("--baud", type=int, default=None, help="UART baudrate (default: from config.json or 115200)")
    ap.add_argument("--repeat", type=int, default=3, help="Number of random test images (CLI mode)")
    ap.add_argument("--check-only", action="store_true", help="Only run the NumPy INT8 replica offline")
    ap.add_argument("--ui", action="store_true", help="Launch the interactive Gradio drawing interface")
    args = ap.parse_args()

    cfg, params_meta, layers, weights_bin = load_bundle(args.bundle)
    baudrate = int(args.baud if args.baud is not None else cfg.get("uart", {}).get("baudrate", 115200))
    img_base = int(cfg["memory"]["img_base_addr"], 16)
    weight_base = int(cfg["memory"]["weight_base_addr"], 16)
    out_count = int(cfg["io"]["output"]["bytes"])

    _BUNDLE_STATE.update({
        "baud": baudrate,
        "img_base": img_base,
        "weight_base": weight_base,
        "out_count": out_count,
        "layers": layers,
        "weights_bin": weights_bin,
        "in_scale": float(params_meta["input_scale"]),
        "out_scale": float(params_meta["output_scale"]),
    })

    print(f"[INFO] weights.bin={len(weights_bin)} B ({len(weights_bin)/1024:.1f} KiB), "
          f"spill={cfg['memory']['spill_bytes']} B, in_scale={params_meta['input_scale']:.6f}, "
          f"out_scale={params_meta['output_scale']:.6f}")

    if args.ui:
        launch_gradio_ui(default_port=args.port)
        return

    rng = np.random.default_rng(42)
    sample = rng.integers(0, 32, size=(28, 28, 1), dtype=np.int8)
    exp0 = numpy_forward(sample, layers)
    print(f"[REF ] NumPy INT8 sample[0]: {exp0.tolist()} (argmax={int(np.argmax(exp0))})")

    if args.check_only:
        return

    if not HAS_SERIAL:
        print("[FAIL] pyserial not installed. Run inside the managed venv or install pyserial.", file=sys.stderr)
        sys.exit(1)

    with serial.Serial(args.port, baudrate, timeout=2.0) as ser:
        time.sleep(0.2)
        ser.reset_input_buffer()
        ser.write(bytes([CMD_VERSION]))
        ser.flush()
        ver = ser.read(1)
        if not ver:
            print(f"[FAIL] No response from FPGA on {args.port}", file=sys.stderr)
            sys.exit(1)
        print(f"[OK  ] Connected to FPGA on {args.port} @ {baudrate} baud (proto v{ver[0]}).")

        uart_write_mem(ser, weight_base, weights_bin, show_progress=True)

        failed = 0
        for run_idx in range(args.repeat):
            img = sample if run_idx == 0 else rng.integers(0, 32, size=(28, 28, 1), dtype=np.int8)
            exp = numpy_forward(img, layers)
            got, infer_ms = run_fpga_once(ser, img, img_base, weight_base, out_count)
            diff = int(np.max(np.abs(got - exp)))
            tag = "PASS" if diff == 0 else "FAIL"
            if diff != 0:
                failed += 1
            print(f"[{tag}] run {run_idx}: max_diff={diff} (wall+poll={infer_ms:.1f} ms)")
            print(f"       exp={exp.tolist()}")
            print(f"       got={got.tolist()}")

        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main()
