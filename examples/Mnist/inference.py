#!/usr/bin/env python3
# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""
SpinalML MNIST Interactive Demo with Tang Primer 20K Hardware Inference.
Loads hardware layout and packed weights from config.json + weights.bin
and runs live UART inference side-by-side with a bit-exact NumPy W4A8 replica.
"""

import argparse
import atexit
import json
import struct
import sys
import threading
import time
from pathlib import Path
import numpy as np

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

# UART bridge opcodes (see docs/uart_bridge.md)
CMD_CSR_WRITE   = 0x43  # 'C'
CMD_MEM_WRITE   = 0x57  # 'W'
CMD_READ_LOGITS = 0x52  # 'R'
CMD_STATUS      = 0x53  # 'S'
CMD_VERSION     = 0x56  # 'V'

ROOT_DIR = Path(__file__).parent
CONFIG_FILE = ROOT_DIR / "config.json"
WEIGHTS_NPZ_FILE = ROOT_DIR / "Mnist_weights.npz"

DEFAULT_PORT = "COM8" if sys.platform == "win32" else "/dev/ttyUSB0"
RUNTIME_PORT = DEFAULT_PORT

# Runtime parameters loaded from config.json (fallback defaults match tang-primer-20k BRAM map)
DEFAULT_BAUD     = 115200
IMG_BASE_ADDR    = 0x10000
WEIGHT_BASE_ADDR = 0x20000
NUM_CLASSES      = 10
OUT_SCALE        = 0.25
AXI_BYTES        = 8
WEIGHTS_BLOB     = None

# Quantization parameters matching exported weights.bin for the NumPy golden replica
FOLDED_SHIFT0 = 9
FOLDED_MUL0   = 1536  # gain0 = 1536 / 512 = 3.0
FOLDED_SHIFT1 = 10

MODEL_DATA = None
FOLDED_PARAMS = None
_WEIGHTS_LOADED_PORT = None
_SERIAL_LOCK = threading.Lock()
_SERIAL_CONN = None
_SERIAL_KEY = None


def _close_serial_locked():
    """Closes the cached serial connection (caller must hold `_SERIAL_LOCK`)."""
    global _SERIAL_CONN, _SERIAL_KEY, _WEIGHTS_LOADED_PORT
    if _SERIAL_CONN is not None:
        try:
            _SERIAL_CONN.close()
        except Exception:
            pass
    _SERIAL_CONN = None
    _SERIAL_KEY = None
    _WEIGHTS_LOADED_PORT = None


atexit.register(_close_serial_locked)


def _get_serial_connection(port: str, baud: int):
    """Returns a persistent open serial connection, verifying protocol v1 on open."""
    global _SERIAL_CONN, _SERIAL_KEY
    if _SERIAL_CONN is not None and getattr(_SERIAL_CONN, "is_open", False) and _SERIAL_KEY == (port, baud):
        return _SERIAL_CONN

    _close_serial_locked()
    ser = serial.Serial(port=port, baudrate=baud, timeout=1.0, write_timeout=1.0)
    try:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
        ser.write(bytes([CMD_VERSION]))
        ser.flush()
        v_resp = ser.read(1)
        if len(v_resp) != 1 or v_resp[0] != 0x01:
            raise ConnectionError(f"FPGA not responding with protocol v1 on {port} @ {baud}")
    except Exception:
        try:
            ser.close()
        except Exception:
            pass
        raise

    _SERIAL_CONN = ser
    _SERIAL_KEY = (port, baud)
    return ser


def _rne_shift(val: int, shift: int) -> int:
    """Bit-exact replica of PostQuantMath.runtimeShiftRound (round-to-nearest-even)."""
    if shift <= 0:
        return int(val)
    raw = val >> shift
    guard = (val >> (shift - 1)) & 1
    sticky = (val & ((1 << (shift - 1)) - 1)) != 0 if shift >= 2 else False
    return raw + (1 if (guard and (sticky or (raw & 1))) else 0)


def _quantize_fc_params(model_data: dict, out_gain: float) -> dict:
    """Quantizes float FC weights/biases into W4A8 integer params for the NumPy replica."""
    fcW = model_data["fcW"]
    fcB = model_data["fcB"]
    act_scale = float(model_data["convScale"]) / (FOLDED_MUL0 / float(1 << FOLDED_SHIFT0))
    w_steps = np.maximum(np.max(np.abs(fcW), axis=1), 1e-6) / 7.0
    fcWq = np.clip(np.round(fcW / w_steps[:, None]), -7, 7).astype(np.int32)
    mul1 = np.round(w_steps * act_scale * out_gain * float(1 << FOLDED_SHIFT1)).astype(np.int32)
    fcBq = np.round(fcB / (w_steps * act_scale)).astype(np.int32)
    return {"fcWq": fcWq, "fcBq": fcBq, "mul1": mul1}


def _load_artifacts():
    """Loads config.json, weights.bin, and the NumPy reference parameters."""
    global DEFAULT_BAUD, IMG_BASE_ADDR, WEIGHT_BASE_ADDR, NUM_CLASSES, OUT_SCALE
    global WEIGHTS_BLOB, MODEL_DATA, FOLDED_PARAMS

    weights_bin_name = "weights.bin"
    if CONFIG_FILE.exists():
        cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        mem = cfg.get("memory", {})
        uart = cfg.get("uart", {})
        out_io = cfg.get("io", {}).get("output", {})
        arts = cfg.get("artifacts", {})

        IMG_BASE_ADDR = int(str(mem.get("img_base_addr", "0x10000")), 16)
        WEIGHT_BASE_ADDR = int(str(mem.get("weight_base_addr", "0x20000")), 16)
        DEFAULT_BAUD = int(uart.get("baudrate", DEFAULT_BAUD))
        NUM_CLASSES = int(np.prod(out_io.get("shape", [NUM_CLASSES])))
        OUT_SCALE = float(out_io.get("scale", OUT_SCALE))
        AXI_BYTES = max(1, int(mem.get("axi_data_bits", 64)) // 8)
        weights_bin_name = arts.get("weights", weights_bin_name)

    weights_bin_path = ROOT_DIR / weights_bin_name
    if weights_bin_path.exists():
        WEIGHTS_BLOB = weights_bin_path.read_bytes()

    if WEIGHTS_NPZ_FILE.exists():
        data = np.load(WEIGHTS_NPZ_FILE)
        MODEL_DATA = {
            "convWq": data["convWq"],
            "convBq": data["convBq"],
            "fcW": data["fcW"],
            "fcB": data["fcB"],
            "convScale": float(data["convScale"]),
        }
        FOLDED_PARAMS = _quantize_fc_params(MODEL_DATA, 1.0 / OUT_SCALE)

    w_len = len(WEIGHTS_BLOB) if WEIGHTS_BLOB is not None else 0
    print(f"[INFO] Config={CONFIG_FILE.name}, weights.bin={w_len}B, out_scale={OUT_SCALE}")


try:
    _load_artifacts()
except Exception as e:
    print(f"[WARNING] Failed to load runtime artifacts: {e}")


def softmax(x: np.ndarray) -> np.ndarray:
    """Stable softmax computation."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def preprocess_canvas_image(image_input):
    """
    Extracts, centers, and binarizes drawn canvas strokes to a 28x28 grid.
    Returns (canvas_28: uint8 (28,28) in {0,1}, raw_bytes: 784 bytes).
    """
    from PIL import Image
    if image_input is None:
        return None, None

    if isinstance(image_input, dict):
        img_arr = image_input.get("composite", image_input.get("background"))
    else:
        img_arr = image_input

    if img_arr is None:
        return None, None

    if isinstance(img_arr, np.ndarray):
        if len(img_arr.shape) == 3:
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

    # Invert colors if drawn dark-on-light
    if np.mean(arr) > 127:
        arr = 255.0 - arr

    if np.max(arr) < 20:
        return None, None

    binary = (arr > 40).astype(np.uint8)
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    if not np.any(rows) or not np.any(cols):
        return None, None

    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    crop = arr[ymin:ymax+1, xmin:xmax+1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    crop_pil = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS)
    crop_resized = (np.array(crop_pil) > 35).astype(np.uint8)

    canvas_28 = np.zeros((28, 28), dtype=np.uint8)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas_28[y_off:y_off+new_h, x_off:x_off+new_w] = crop_resized

    if np.sum(canvas_28) < 90:
        dilated = canvas_28.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(canvas_28, dy, axis=0), dx, axis=1)
                dilated = np.maximum(dilated, shifted)
        canvas_28 = dilated

    return canvas_28, canvas_28.tobytes()


def _realign_weights_64_to_128(blob: bytes) -> bytes:
    """Re-aligns 64-bit Mnist weights.bin (6304B) to 128-bit DDR3 AXI beats (6448B)."""
    if len(blob) != 6304:
        return blob
    out = bytearray()
    for t in range(18):
        base = t * 232
        # kTile0 (144B) + kTile1 weights (72B -> pad +8B to 80B) + kTile1 bias/scale (16B)
        out.extend(blob[base : base + 216])
        out.extend(b"\x00" * 8)
        out.extend(blob[base + 216 : base + 232])
    out.extend(blob[4176:])
    return bytes(out)


def enable_128bit_mode():
    """Switches UART memory alignment and Mnist weights.bin to 128-bit AXI4 mode."""
    global AXI_BYTES, WEIGHTS_BLOB, _WEIGHTS_LOADED_PORT
    AXI_BYTES = 16
    if WEIGHTS_BLOB is not None:
        WEIGHTS_BLOB = _realign_weights_64_to_128(WEIGHTS_BLOB)
    _WEIGHTS_LOADED_PORT = None
    w_len = len(WEIGHTS_BLOB) if WEIGHTS_BLOB is not None else 0
    print(f"[INFO] 128-bit AXI4 mode enabled (axi_bytes=16, weights.bin={w_len}B)")


def upload_memory_bytes(ser, base_addr: int, data: bytes):
    """Writes data into FPGA memory over UART 'W' command without artificial delays."""
    if AXI_BYTES > 1 and (len(data) % AXI_BYTES) != 0:
        data = data + (b"\x00" * (AXI_BYTES - (len(data) % AXI_BYTES)))
    packet = bytes([CMD_MEM_WRITE]) + struct.pack("<II", base_addr, len(data)) + data
    chunk_size = 4096
    for i in range(0, len(packet), chunk_size):
        ser.write(packet[i:i + chunk_size])
    ser.flush()


def ensure_weights_uploaded(ser, port: str) -> bool:
    """Uploads weights.bin once per serial port session."""
    global _WEIGHTS_LOADED_PORT
    if _WEIGHTS_LOADED_PORT == port:
        return False
    if WEIGHTS_BLOB is None:
        raise RuntimeError(f"weights.bin not found next to {CONFIG_FILE}")

    upload_memory_bytes(ser, WEIGHT_BASE_ADDR, WEIGHTS_BLOB)
    _WEIGHTS_LOADED_PORT = port
    return True


def _run_inference_txrx(ser, raw_bytes: bytes, port: str):
    """Executes one buffered inference cycle over an already-open serial handle."""
    weights_loaded_just_now = ensure_weights_uploaded(ser, port)
    upload_memory_bytes(ser, IMG_BASE_ADDR, raw_bytes)

    cmds = bytearray()
    for csr_addr, val in ((0x08, IMG_BASE_ADDR), (0x0C, WEIGHT_BASE_ADDR), (0x00, 0x01)):
        cmds.extend(bytes([CMD_CSR_WRITE]) + struct.pack("<II", csr_addr, val))
    cmds.append(CMD_READ_LOGITS)
    ser.write(cmds)
    ser.flush()

    logits_raw = ser.read(NUM_CLASSES)
    if len(logits_raw) != NUM_CLASSES:
        raise TimeoutError(f"Expected {NUM_CLASSES} bytes, received {len(logits_raw)}")

    logits = np.array(
        [struct.unpack("b", bytes([b]))[0] * OUT_SCALE for b in logits_raw],
        dtype=np.float32,
    )
    return logits, weights_loaded_just_now


def infer_on_hardware(raw_bytes: bytes, port: str = DEFAULT_PORT, baud=None):
    """Runs MNIST inference on Tang Primer 20K over a persistent UART link."""
    if baud is None:
        baud = DEFAULT_BAUD
    if not HAS_SERIAL:
        raise RuntimeError("pyserial is not installed.")

    with _SERIAL_LOCK:
        reused = _SERIAL_CONN is not None and _SERIAL_KEY == (port, baud)
        try:
            ser = _get_serial_connection(port, baud)
            return _run_inference_txrx(ser, raw_bytes, port)
        except Exception:
            _close_serial_locked()
            if not reused:
                raise
            ser = _get_serial_connection(port, baud)
            return _run_inference_txrx(ser, raw_bytes, port)


def infer_locally_numpy(pix_28x28: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy W4A8 replica of the GemmFolded hardware datapath."""
    if MODEL_DATA is None or FOLDED_PARAMS is None:
        return np.zeros(NUM_CLASSES, dtype=np.float32)

    convWq = MODEL_DATA["convWq"]
    convBq = MODEL_DATA["convBq"]
    pix_i32 = pix_28x28.astype(np.int32)
    conv_q = np.zeros((2, 24, 24), dtype=np.int32)

    for c in range(2):
        w = convWq[c].reshape(5, 5).astype(np.int32)
        bias = int(convBq[c])
        for y in range(24):
            for x in range(24):
                acc = int(np.sum(pix_i32[y:y+5, x:x+5] * w)) + bias
                s = _rne_shift(acc * FOLDED_MUL0, FOLDED_SHIFT0)
                conv_q[c, y, x] = max(0, min(127, s))

    acts = np.array(
        [int(np.max(conv_q[c, 2*i:2*i+2, 2*j:2*j+2]))
         for i in range(12) for j in range(12) for c in range(2)],
        dtype=np.int32,
    )

    fcWq = FOLDED_PARAMS["fcWq"]
    fcBq = FOLDED_PARAMS["fcBq"]
    mul1 = FOLDED_PARAMS["mul1"]
    logits = np.zeros(NUM_CLASSES, dtype=np.float32)
    for c in range(NUM_CLASSES):
        acc = int(np.sum(acts * fcWq[c])) + int(fcBq[c])
        s = _rne_shift(acc * int(mul1[c]), FOLDED_SHIFT1)
        q_out = max(-128, min(127, s))
        logits[c] = q_out * OUT_SCALE
    return logits


def classify_digit(image_input, port_name):
    """Runs FPGA hardware and NumPy reference inference side-by-side."""
    pix_28x28, raw_bytes = preprocess_canvas_image(image_input)
    empty_dist = {str(i): 0.0 for i in range(NUM_CLASSES)}

    if pix_28x28 is None or raw_bytes is None:
        return empty_dist, "Awaiting input...", empty_dist, "Awaiting input..."

    t0_sw = time.perf_counter()
    sw_logits = infer_locally_numpy(pix_28x28)
    sw_time_ms = (time.perf_counter() - t0_sw) * 1000
    sw_probs = softmax(sw_logits)
    sw_pred = int(np.argmax(sw_probs))
    sw_dict = {str(i): float(sw_probs[i]) for i in range(NUM_CLASSES)}
    sw_info = f"Class {sw_pred} ({sw_probs[sw_pred]*100:.1f}%) | Latency: {sw_time_ms:.2f}ms"

    t0_hw = time.perf_counter()
    try:
        hw_logits, weights_uploaded = infer_on_hardware(raw_bytes, port=port_name)
        hw_time_ms = (time.perf_counter() - t0_hw) * 1000
        hw_probs = softmax(hw_logits)
        hw_pred = int(np.argmax(hw_probs))
        hw_dict = {str(i): float(hw_probs[i]) for i in range(NUM_CLASSES)}
        load_tag = " [Weights Auto-Loaded]" if weights_uploaded else ""
        hw_info = f"Class {hw_pred} ({hw_probs[hw_pred]*100:.1f}%) | RTT: {hw_time_ms:.1f}ms{load_tag}"
    except Exception as e:
        hw_dict = empty_dist
        hw_info = f"FPGA Offline ({e})"

    return hw_dict, hw_info, sw_dict, sw_info


def test_or_initialize_fpga(port_name):
    """Pings the FPGA UART bridge, keeps the persistent port open, and preloads weights.bin."""
    global _WEIGHTS_LOADED_PORT
    if not HAS_SERIAL:
        return "pyserial not installed."
    with _SERIAL_LOCK:
        try:
            ser = _get_serial_connection(port_name, DEFAULT_BAUD)
            ser.write(bytes([CMD_STATUS]))
            ser.flush()
            st_resp = ser.read(1)
            st_byte = st_resp[0] if st_resp else 0

            if WEIGHTS_BLOB is not None:
                upload_memory_bytes(ser, WEIGHT_BASE_ADDR, WEIGHTS_BLOB)
                _WEIGHTS_LOADED_PORT = port_name
                return (
                    f"CONNECTED & READY: Tang Primer 20K on {port_name} "
                    f"(Status: 0x{st_byte:02X}, Weights: {len(WEIGHTS_BLOB)}B loaded at 0x{WEIGHT_BASE_ADDR:X})"
                )
            return f"CONNECTED: Tang Primer 20K on {port_name} (Warning: weights.bin missing)"
        except Exception as e:
            _close_serial_locked()
            return f"FAILED: {e}"


CUSTOM_CSS = """
input[type="range"], .brush-size, [aria-label="Brush size"] {
    display: none !important;
}
"""

_SELFTEST_LABEL = 3
_SELFTEST_BITMAP = [".###.", "#...#", "....#", "..##.", "....#", "....#", ".###."]


def build_selftest_input():
    """Deterministic 5x7 digit bitmap ('3') upscaled x4 into 28x28 uint8."""
    canvas = np.zeros((28, 28), dtype=np.uint8)
    for y, row in enumerate(_SELFTEST_BITMAP):
        for x, ch in enumerate(row):
            if ch == "#":
                canvas[y * 4:y * 4 + 4, x * 4 + 4:x * 4 + 8] = 1
    return _SELFTEST_LABEL, canvas, canvas.tobytes()


def find_responsive_port(explicit_port=None):
    """Returns the first UART port answering protocol v1 ('V'), or None."""
    if not HAS_SERIAL:
        return None

    candidates = []
    if explicit_port:
        candidates.append(explicit_port)
    else:
        candidates.append(DEFAULT_PORT)
        try:
            from serial.tools import list_ports
            for info in list_ports.comports():
                dev = info.device
                if dev in candidates:
                    continue
                low = dev.lower()
                if low.startswith("com") or "usb" in low or "acm" in low:
                    candidates.append(dev)
        except Exception:
            pass

    for port in candidates:
        try:
            ser = serial.Serial(port=port, baudrate=DEFAULT_BAUD, timeout=0.5, write_timeout=0.5)
            ser.reset_input_buffer()
            ser.write(bytes([CMD_VERSION]))
            ser.flush()
            resp = ser.read(1)
            ser.close()
            if len(resp) == 1 and resp[0] == 0x01:
                return port
        except Exception:
            continue
    return None


def run_selftest(port=None, save_results=None, selftest_only=False):
    """Runs deterministic bitmap verification: hardware FPGA vs NumPy W4A8 replica."""
    label, canvas_28, raw_bytes = build_selftest_input()

    print()
    print("=" * 66)
    print(f" MNIST self-test bitmap (digit {label}, deterministic) - hardware vs NumPy baseline")
    print("=" * 66)

    hw_port = find_responsive_port(port)
    if hw_port is None and port:
        print(f" FPGA        : {port} did not answer (protocol v1 ping failed)")
    elif hw_port is None:
        print(" FPGA        : offline (no UART port answering protocol v1)")
    else:
        print(f" FPGA        : {hw_port}")

    sw_logits = infer_locally_numpy(canvas_28)
    sw_probs = softmax(sw_logits)
    sw_pred = int(np.argmax(sw_probs))

    row = {
        "digit": label,
        "sw_logits": [float(v) for v in sw_logits],
        "sw_pred": sw_pred,
        "sw_conf": float(sw_probs[sw_pred]),
        "sw_correct": sw_pred == label,
    }

    if hw_port is not None:
        hw_logits, _uploaded = infer_on_hardware(raw_bytes, port=hw_port)
        hw_probs = softmax(hw_logits)
        hw_pred = int(np.argmax(hw_probs))
        row.update({
            "hw_logits": [float(v) for v in hw_logits],
            "hw_pred": hw_pred,
            "hw_conf": float(hw_probs[hw_pred]),
            "hw_correct": hw_pred == label,
            "agree": hw_pred == sw_pred,
            "max_delta": float(np.max(np.abs(hw_logits - sw_logits))),
            "exact": bool(np.array_equal(hw_logits, sw_logits)),
        })
        print(f" {'digit':>5} | {'HW':>4} {'conf':>6} | {'NumPy':>5} {'conf':>6} | {'agree':>5} | {'max|dLogit|':>11}")
        print("-" * 66)
        print(
            f" {label:>5} | {hw_pred:>4} {row['hw_conf']*100:>5.1f}% | "
            f"{sw_pred:>5} {row['sw_conf']*100:>5.1f}% | "
            f"{'yes' if row['agree'] else 'NO':>5} | {row['max_delta']:>11.4f}"
            f"{'' if row['hw_correct'] else '  <- HW MISS'}"
        )
        print("-" * 66)
        print(f" HW==NumPy : {'yes' if row['agree'] else 'NO'}"
              f"   |  logits bit-exact : {'yes' if row['exact'] else 'no'}")
        print(" HW logits : " + " ".join(f"{v:+.2f}" for v in hw_logits))
    else:
        print(f" {'digit':>5} | {'NumPy':>5} {'conf':>6} | {'expected':>8}")
        print("-" * 40)
        print(f" {label:>5} | {sw_pred:>5} {row['sw_conf']*100:>5.1f}% | "
              f"{'ok' if row['sw_correct'] else 'MISS':>8}")

    if save_results:
        Path(save_results).write_text(
            json.dumps({"port": hw_port, "row": row}, indent=2), encoding="utf-8"
        )
        print(f" [selftest] results written to {save_results}")
    print("=" * 66)
    print()

    if selftest_only and hw_port is None:
        sys.exit(1)
    return hw_port


def create_demo():
    """Builds the Gradio UI."""
    try:
        import gradio as gr
    except ImportError:
        print("[ERROR] Gradio is required. Run 'pip install -r requirements.txt'")
        sys.exit(1)
    with gr.Blocks(title="SpinalML Tang Primer 20K MNIST Demo") as demo:
        gr.Markdown("# SpinalML: Real-Time MNIST Hardware vs Software Inference")
        gr.Markdown(
            "Draw a digit from **0 to 9** on the canvas. "
            "The system simultaneously runs the **physical Tang Primer 20K FPGA** accelerator over UART "
            "and the **NumPy reference** side-by-side for live in-circuit verification."
        )

        with gr.Row():
            with gr.Column(scale=4):
                canvas = gr.Sketchpad(
                    label="Digit Canvas (280x280)",
                    type="numpy",
                    image_mode="L",
                    canvas_size=(280, 280),
                    brush=gr.Brush(colors=["#000000"], color_mode="fixed", default_size=12),
                )

                gr.Markdown("#### FPGA Hardware Link")
                with gr.Row():
                    port_input = gr.Textbox(label="UART Port", value=RUNTIME_PORT, scale=1)
                    init_btn = gr.Button("Connect & Load Weights", variant="primary", scale=1)

            with gr.Column(scale=7):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Tang Primer 20K (Physical FPGA)")
                        hw_label = gr.Label(label="FPGA Confidence Scores", num_top_classes=3)
                        hw_info = gr.Textbox(label="Hardware Telemetry", interactive=False)

                    with gr.Column(scale=1):
                        gr.Markdown("### NumPy Reference (Software Golden)")
                        sw_label = gr.Label(label="Software Confidence Scores", num_top_classes=3)
                        sw_info = gr.Textbox(label="Software Telemetry", interactive=False)

                conn_status = gr.Textbox(label="Link Status", interactive=False)

        gr.Markdown(
            "<div style='text-align: center; color: #6b7280; font-size: 0.8rem; margin-top: 1.5rem;'>"
            "Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT"
            "</div>"
        )

        canvas.change(
            fn=classify_digit,
            inputs=[canvas, port_input],
            outputs=[hw_label, hw_info, sw_label, sw_info]
        )
        init_btn.click(fn=test_or_initialize_fpga, inputs=[port_input], outputs=[conn_status])

    return demo


def main():
    global RUNTIME_PORT, DEFAULT_BAUD
    parser = argparse.ArgumentParser(
        description="SpinalML MNIST demo: Tang Primer 20K hardware vs NumPy reference."
    )
    parser.add_argument("--selftest-only", action="store_true",
                        help="Run the deterministic bitmap baseline and exit (no Gradio)")
    parser.add_argument("--no-selftest", action="store_true",
                        help="Skip the terminal baseline entirely")
    parser.add_argument("--port", default=None,
                        help=f"UART port for the baseline and the UI default (default: {DEFAULT_PORT})")
    parser.add_argument("--baud", type=int, default=None,
                        help=f"Override UART baudrate from {CONFIG_FILE.name} (default: {DEFAULT_BAUD})")
    parser.add_argument("--save-results", default=None, metavar="JSON",
                        help="Write baseline logits/predictions to JSON")
    parser.add_argument("--128", dest="axi_128", action="store_true",
                        help="Use 128-bit AXI4 communication/weight alignment (tang-primer-20k-ddr3)")
    args = parser.parse_args()

    if args.baud is not None:
        DEFAULT_BAUD = args.baud

    if args.axi_128 or AXI_BYTES == 16:
        enable_128bit_mode()

    baseline_port = None
    if args.selftest_only or not args.no_selftest:
        baseline_port = run_selftest(
            port=args.port,
            save_results=args.save_results,
            selftest_only=args.selftest_only,
        )
    if args.selftest_only:
        sys.exit(0)

    RUNTIME_PORT = baseline_port or args.port or DEFAULT_PORT
    demo = create_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, css=CUSTOM_CSS)


if __name__ == "__main__":
    main()
