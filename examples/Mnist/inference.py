#!/usr/bin/env python3
# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""
SpinalML MNIST Interactive Demo with Tang Primer 20K Hardware Inference.
Allows drawing digits on a canvas and classifying them in real-time
either via physical FPGA hardware over UART (W4A8 architecture) or via the local NumPy replica.
"""

import sys
import json
import time
import math
import struct
import argparse
from pathlib import Path
import numpy as np

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

# Protocol opcodes matching UartBridge & docs/uart_bridge.md
CMD_CSR_WRITE   = 0x43  # 'C'
CMD_MEM_WRITE   = 0x57  # 'W'
CMD_READ_LOGITS = 0x52  # 'R'
CMD_STATUS      = 0x53  # 'S'
CMD_VERSION     = 0x56  # 'V'

DEFAULT_PORT = "COM8" if sys.platform == "win32" else "/dev/ttyUSB0"
DEFAULT_BAUD = 115200
RUNTIME_PORT = DEFAULT_PORT
RUNTIME_ENGINE = "folded"  # "folded" (MnistFolded I8 DDR3) or "dataflow" (legacy FP8)

FOLDED_SHIFT0 = 9
FOLDED_MUL0 = 1536       # gain0 = 1536 / 512 = 3.0
FOLDED_SHIFT1 = 10
FOLDED_OUT_GAIN = 4.0    # int8 logits scaled by 4.0

IMG_BASE_ADDR    = 0x10000  # Virtual BRAM index 0
WEIGHT_BASE_ADDR = 0x20000  # Virtual BRAM index 2048
NUM_CLASSES      = 10

# State tracking for uploaded weights
_WEIGHTS_LOADED_KEY = None

# Load pre-quantized weights from Mnist_weights.npz
WEIGHTS_FILE = Path(__file__).parent / "Mnist_weights.npz"
MODEL_DATA = None
HARDWARE_PAYLOAD = None
FOLDED_PAYLOAD = None
FOLDED_PARAMS = None


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _rne_shift(val: int, shift: int) -> int:
    """Bit-exact replica of PostQuantMath.runtimeShiftRound (RNE)."""
    if shift <= 0:
        return int(val)
    raw = val >> shift
    guard = (val >> (shift - 1)) & 1
    sticky = (val & ((1 << (shift - 1)) - 1)) != 0 if shift >= 2 else False
    return raw + (1 if (guard and (sticky or (raw & 1))) else 0)


def _quantize_folded_mnist(model_data: dict) -> dict:
    """Quantizes float FC weights/biases into W4A8 integer params matching Model.scala shifts."""
    fcW = model_data["fcW"]
    fcB = model_data["fcB"]
    convScale = float(model_data["convScale"])
    gain0 = FOLDED_MUL0 / float(1 << FOLDED_SHIFT0)
    act_scale = convScale / gain0

    w_steps = np.maximum(np.max(np.abs(fcW), axis=1), 1e-6) / 7.0
    fcWq = np.clip(np.round(fcW / w_steps[:, None]), -7, 7).astype(np.int32)
    mul1 = np.round(w_steps * act_scale * FOLDED_OUT_GAIN * float(1 << FOLDED_SHIFT1)).astype(np.int32)
    bq = np.round(fcB / (w_steps * act_scale)).astype(np.int32)
    return {"fcWq": fcWq, "fcBq": bq, "mul1": mul1}


def _pack_w4_word_into(buf: bytearray, offset: int, w_vals_4x4: list):
    """Packs a 4x4 (macN=4, macK=4) 4-bit nibble tile into 8 bytes (little-endian nibbles)."""
    for elem_idx, w_val in enumerate(w_vals_4x4):
        byte_off = offset + (elem_idx // 2)
        nib = int(w_val) & 0xF
        if (elem_idx & 1) == 0:
            buf[byte_off] = (buf[byte_off] & 0xF0) | nib
        else:
            buf[byte_off] = (buf[byte_off] & 0x0F) | (nib << 4)


def _build_folded_mnist_payload(model_data: dict, fparams: dict) -> bytes:
    """
    Packs Conv2D(1->2, 5x5) + Linear(288->10) in exact FoldedPlan.buildWeightBlob DDR layout
    for EngineConfig.tang20kCompact (macN=4, macK=4, tileMax=(32,32,64), axiBytes=16).
    """
    convWq = model_data["convWq"]
    convBq = model_data["convBq"]
    fcWq = fparams["fcWq"]
    fcBq = fparams["fcBq"]
    mul1 = fparams["mul1"]

    macN, macK, axi_bytes = 4, 4, 16
    max_tile_m, max_chunks_k = 32, 16
    word_bytes = 8

    # Compute exact total size
    # Conv2D: mTot=576 (18 M-tiles), nTot=2 (1 N-tile, nGrps=1), kTiles=2 (16 + 9)
    conv_pass_sizes = []
    for _m in range(0, 576, max_tile_m):
        for cur_chunks in (16, 9):
            w_align = _align_up(1 * cur_chunks * word_bytes, axi_bytes)
            bs_align = _align_up(2 * 8, axi_bytes)
            conv_pass_sizes.append((w_align, w_align + bs_align))
    # Linear: mTot=1, nTot=10 (nGrps=3), kTiles=5 (16,16,16,16,8)
    lin_pass_sizes = []
    for cur_chunks in (16, 16, 16, 16, 8):
        w_align = _align_up(3 * cur_chunks * word_bytes, axi_bytes)
        bs_align = _align_up(10 * 8, axi_bytes)
        lin_pass_sizes.append((w_align, w_align + bs_align))

    total_bytes = sum(t for _, t in conv_pass_sizes) + sum(t for _, t in lin_pass_sizes)
    blob = bytearray(total_bytes)
    ddr_cursor = 0

    # 1. Conv2D passes: nStart=0, mStart=0..544 step 32, kt=0..1
    p_idx = 0
    for _m in range(0, 576, max_tile_m):
        for k_off, cur_chunks in ((0, 16), (16, 9)):
            w_align, w_total = conv_pass_sizes[p_idx]
            p_idx += 1
            cursor = ddr_cursor
            for kc in range(cur_chunks):
                tap = k_off + kc
                vals = []
                for n in range(macN):
                    for k in range(macK):
                        if n < 2 and k == 0 and tap < 25:
                            vals.append(int(convWq[n, tap]))
                        else:
                            vals.append(0)
                _pack_w4_word_into(blob, cursor, vals)
                cursor += word_bytes
            bs_cursor = ddr_cursor + w_align
            for n in range(2):
                struct.pack_into("<ii", blob, bs_cursor + n * 8, int(convBq[n]), FOLDED_MUL0)
            ddr_cursor += w_total

    # 2. Linear passes: nStart=0, mStart=0, kt=0..4
    for kt_idx, (k_off, cur_chunks) in enumerate(((0, 16), (16, 16), (32, 16), (48, 16), (64, 8))):
        w_align, w_total = lin_pass_sizes[kt_idx]
        cursor = ddr_cursor
        for ng in range(3):
            for kc in range(cur_chunks):
                kc_global = k_off + kc
                vals = []
                for n in range(macN):
                    out_col = ng * macN + n
                    for k in range(macK):
                        k_idx = kc_global * macK + k
                        if out_col < 10 and k_idx < 288:
                            vals.append(int(fcWq[out_col, k_idx]))
                        else:
                            vals.append(0)
                _pack_w4_word_into(blob, cursor, vals)
                cursor += word_bytes
        bs_cursor = ddr_cursor + w_align
        for n in range(10):
            struct.pack_into("<ii", blob, bs_cursor + n * 8, int(fcBq[n]), int(mul1[n]))
        ddr_cursor += w_total

    return bytes(blob)


def _pad_payload_128(raw: bytes) -> bytes:
    """Re-pads the 64-bit (8 B beat) MNIST payload to 128-bit (16 B beat) DDR3 alignment."""
    if len(raw) == 2936:
        # conv (36 B) padded to 48 B (3x16B), fc (2890 B) padded to 2896 B (181x16B)
        return raw[:36] + (b"\x00" * 12) + raw[40:2930] + (b"\x00" * 6)
    return raw


if WEIGHTS_FILE.exists():
    try:
        data = np.load(WEIGHTS_FILE)
        MODEL_DATA = {
            "convWq": data["convWq"],
            "convBq": data["convBq"],
            "fcW": data["fcW"],
            "fcB": data["fcB"],
            "convScale": float(data["convScale"]),
        }
        if "hardware_payload" in data:
            HARDWARE_PAYLOAD = _pad_payload_128(bytes(data["hardware_payload"]))
        FOLDED_PARAMS = _quantize_folded_mnist(MODEL_DATA)
        FOLDED_PAYLOAD = _build_folded_mnist_payload(MODEL_DATA, FOLDED_PARAMS)
        print(
            f"[INFO] Loaded weights from {WEIGHTS_FILE.name} "
            f"(dataflow={len(HARDWARE_PAYLOAD) if HARDWARE_PAYLOAD else 0}B, "
            f"folded={len(FOLDED_PAYLOAD)}B)"
        )
    except Exception as e:
        print(f"[WARNING] Could not load local weights: {e}")


def encode_e4m3(f: float) -> int:
    """Encodes a float to 8-bit FP8 (E4M3: 1 sign, 4 exp, 3 mantissa, bias 7)."""
    if f == 0.0:
        return 0
    sign = 0x80 if f < 0 else 0
    a = abs(float(f))
    if a >= (2.0 ** -6):
        e = int(math.floor(math.log2(a)))
        mF = a / (2.0 ** e)
        if mF >= 2.0:
            mF /= 2.0
            e += 1
        m = int(math.floor((mF - 1) * 8 + 0.5))
        if m == 8:
            m = 0
            e += 1
        eb = e + 7
        return sign | (eb << 3) | m
    else:
        m = int(math.floor(a * 512 + 0.5))
        return sign | m


def decode_e4m3(b: int) -> float:
    """Decodes an 8-bit FP8 (E4M3) byte to float."""
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0:
        val = (mant / 8.0) * (2.0 ** -6)
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return sign * val


def softmax(x: np.ndarray) -> np.ndarray:
    """Stable softmax computation."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def preprocess_canvas_image(image_input):
    """
    Extracts, centers, and binarizes drawn canvas strokes to a 28x28 grid.
    Returns:
        canvas_28: (28, 28) uint8 array with values in {0, 1}
        raw_bytes: 784 bytes (0x00 or 0x01) formatted for FPGA upload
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
                # Use alpha channel if background is transparent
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

    # Invert colors if needed (digit drawn in dark on light background)
    if np.mean(arr) > 127:
        arr = 255.0 - arr

    if np.max(arr) < 20:
        return None, None

    # Binarize strokes (white digits > 40 on black background)
    binary = (arr > 40).astype(np.uint8)

    # Center bounding box in a 20x20 area within 28x28 canvas (MNIST standard)
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    if not np.any(rows) or not np.any(cols):
        return None, None

    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    # Crop the grayscale image directly with bounding box
    crop = arr[ymin:ymax+1, xmin:xmax+1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    # Downscale grayscale with antialiasing (LANCZOS)
    crop_pil = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS)
    # Threshold at > 35 to ensure unbroken solid stroke thickness (2-3 pixels wide in 28x28)
    crop_resized = (np.array(crop_pil) > 35).astype(np.uint8)

    canvas_28 = np.zeros((28, 28), dtype=np.uint8)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas_28[y_off:y_off+new_h, x_off:x_off+new_w] = crop_resized

    # Ensure solid stroke thickness (2-3 pixels wide for MNIST)
    if np.sum(canvas_28) < 90:
        dilated = canvas_28.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(canvas_28, dy, axis=0), dx, axis=1)
                dilated = np.maximum(dilated, shifted)
        canvas_28 = dilated

    raw_bytes = canvas_28.tobytes()
    return canvas_28, raw_bytes


def upload_memory_bytes(ser, base_addr: int, data: bytes):
    """
    Sends data into FPGA BRAM via UART 'W' command, chunked in 256-byte blocks.
    """
    length = len(data)
    header = bytes([CMD_MEM_WRITE]) + struct.pack("<II", base_addr, length)
    ser.write(header)
    ser.flush()

    chunk_size = 256
    for i in range(0, length, chunk_size):
        chunk = data[i:i+chunk_size]
        ser.write(chunk)
        ser.flush()
        time.sleep(0.002)


def _active_payload():
    return FOLDED_PAYLOAD if RUNTIME_ENGINE == "folded" else HARDWARE_PAYLOAD


def ensure_weights_uploaded(ser, port: str):
    """Ensures model weights for the active engine are loaded to FPGA DDR3 at 0x20000."""
    global _WEIGHTS_LOADED_KEY
    key = (port, RUNTIME_ENGINE)
    if _WEIGHTS_LOADED_KEY == key:
        return False  # Already loaded

    payload = _active_payload()
    if payload is None:
        raise RuntimeError(f"Hardware weight payload not found for engine '{RUNTIME_ENGINE}'.")

    upload_memory_bytes(ser, WEIGHT_BASE_ADDR, payload)
    _WEIGHTS_LOADED_KEY = key
    return True


def infer_on_hardware(raw_bytes: bytes, port: str = DEFAULT_PORT, baud: int = DEFAULT_BAUD):
    """
    Transmits input image to Tang Primer 20K FPGA over UART and reads back 10 logits.
    Supports both GemmFolded (signed int8 logits) and legacy dataflow (FP8 E4M3 logits).
    """
    if not HAS_SERIAL:
        raise RuntimeError("pyserial is not installed.")

    ser = serial.Serial(port=port, baudrate=baud, timeout=1.0, write_timeout=1.0)
    try:
        ser.reset_input_buffer()
        ser.reset_output_buffer()

        # 1. Ping Protocol Version ('V')
        ser.write(bytes([CMD_VERSION]))
        ser.flush()
        v_resp = ser.read(1)
        if len(v_resp) != 1 or v_resp[0] != 0x01:
            raise ConnectionError(f"FPGA not responding with protocol v1 on {port}")

        # 2. Ensure weights are present at 0x20000
        weights_loaded_just_now = ensure_weights_uploaded(ser, port)

        # 3. Upload 28x28 Input Image (784 bytes) at 0x10000 ('W')
        upload_memory_bytes(ser, IMG_BASE_ADDR, raw_bytes)

        # 4. Configure CSRs
        # CSR 0x08: Image Base Address
        ser.write(bytes([CMD_CSR_WRITE]) + struct.pack("<II", 0x08, IMG_BASE_ADDR))
        ser.flush()
        time.sleep(0.002)

        # CSR 0x0C: Weights Base Address
        ser.write(bytes([CMD_CSR_WRITE]) + struct.pack("<II", 0x0C, WEIGHT_BASE_ADDR))
        ser.flush()
        time.sleep(0.002)

        # CSR 0x30: Runtime Dequantization Scale (FP8 E4M3 encoded, dataflow only)
        if RUNTIME_ENGINE == "dataflow" and MODEL_DATA and "convScale" in MODEL_DATA:
            scale_code = encode_e4m3(MODEL_DATA["convScale"])
            ser.write(bytes([CMD_CSR_WRITE]) + struct.pack("<II", 0x30, scale_code))
            ser.flush()
            time.sleep(0.002)

        # CSR 0x00: Trigger Inference (start pulse)
        ser.write(bytes([CMD_CSR_WRITE]) + struct.pack("<II", 0x00, 0x01))
        ser.flush()

        # Wait for inference completion (~0.9 ms folded / ~0.3 ms dataflow at 27 MHz)
        time.sleep(0.02)

        # 5. Read 10 Output Logits ('R')
        ser.write(bytes([CMD_READ_LOGITS]))
        ser.flush()
        logits_raw = ser.read(NUM_CLASSES)
        if len(logits_raw) != NUM_CLASSES:
            raise TimeoutError(f"Expected {NUM_CLASSES} bytes, received {len(logits_raw)}")

        if RUNTIME_ENGINE == "folded":
            logits = np.array(
                [struct.unpack("b", bytes([b]))[0] / FOLDED_OUT_GAIN for b in logits_raw],
                dtype=np.float32,
            )
        else:
            logits = np.array([decode_e4m3(b) for b in logits_raw], dtype=np.float32)
        return logits, weights_loaded_just_now
    finally:
        ser.close()


def infer_locally_numpy(pix_28x28: np.ndarray) -> np.ndarray:
    """
    Bit-exact software replica of the active hardware accelerator forward pass.
    """
    if MODEL_DATA is None:
        return np.zeros(NUM_CLASSES, dtype=np.float32)

    convWq = MODEL_DATA["convWq"]
    convBq = MODEL_DATA["convBq"]

    if RUNTIME_ENGINE == "folded":
        if FOLDED_PARAMS is None:
            return np.zeros(NUM_CLASSES, dtype=np.float32)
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
            logits[c] = q_out / FOLDED_OUT_GAIN
        return logits

    fcW = MODEL_DATA["fcW"]
    fcB = MODEL_DATA["fcB"]
    convScale = MODEL_DATA["convScale"]

    # 1. Conv2D (1 -> 2 channels, 5x5 valid pad, I16 accum)
    conv_out = np.zeros((2, 24, 24), dtype=np.int32)
    for c in range(2):
        w = convWq[c].reshape(5, 5)
        bias = int(convBq[c])
        for y in range(24):
            for x in range(24):
                patch = pix_28x28[y:y+5, x:x+5]
                acc = int(np.sum(patch * w)) + bias
                conv_out[c, y, x] = max(acc, 0)  # ReLU

    # 2. MaxPool2D (2x2, stride 2) -> (2, 12, 12), Cast to FP8 E4M3 in features-last order
    acts = []
    for i in range(12):
        for j in range(12):
            for c in range(2):
                v = int(np.max(conv_out[c, 2*i:2*i+2, 2*j:2*j+2]))
                f_val = decode_e4m3(encode_e4m3(v * convScale))
                acts.append(f_val)
    acts = np.array(acts, dtype=np.float32)

    # 3. Linear (288 -> 10) in FP8 domain
    w_mat = np.array([[decode_e4m3(encode_e4m3(x)) for x in row] for row in fcW], dtype=np.float32)
    b_vec = np.array([decode_e4m3(encode_e4m3(x)) for x in fcB], dtype=np.float32)
    logits = w_mat @ acts + b_vec
    return logits


def classify_digit(image_input, port_name):
    """
    Main prediction pipeline called when the drawing canvas changes.
    Runs both FPGA Hardware and NumPy Software replica side-by-side.
    """
    pix_28x28, raw_bytes = preprocess_canvas_image(image_input)
    empty_dist = {str(i): 0.0 for i in range(10)}

    if pix_28x28 is None or raw_bytes is None:
        return (
            empty_dist, "Awaiting input...",
            empty_dist, "Awaiting input..."
        )

    # 1. Software Reference Inference (NumPy Golden Replica)
    t0_sw = time.perf_counter()
    sw_logits = infer_locally_numpy(pix_28x28)
    sw_time_ms = (time.perf_counter() - t0_sw) * 1000
    sw_probs = softmax(sw_logits)
    sw_pred = int(np.argmax(sw_probs))
    sw_dict = {str(i): float(sw_probs[i]) for i in range(10)}
    sw_info = f"Class {sw_pred} ({sw_probs[sw_pred]*100:.1f}%) | Latency: {sw_time_ms:.2f}ms"

    # 2. Physical Hardware Inference (Tang Primer 20K FPGA over UART)
    hw_pred = None
    t0_hw = time.perf_counter()
    try:
        hw_logits, weights_uploaded = infer_on_hardware(raw_bytes, port=port_name)
        hw_time_ms = (time.perf_counter() - t0_hw) * 1000
        hw_probs = softmax(hw_logits)
        hw_pred = int(np.argmax(hw_probs))
        hw_dict = {str(i): float(hw_probs[i]) for i in range(10)}
        load_tag = " [Weights Auto-Loaded]" if weights_uploaded else ""
        hw_info = f"Class {hw_pred} ({hw_probs[hw_pred]*100:.1f}%) | RTT: {hw_time_ms:.1f}ms{load_tag}"
    except Exception as e:
        hw_dict = empty_dist
        hw_info = f"FPGA Offline ({e})"

    return hw_dict, hw_info, sw_dict, sw_info


def test_or_initialize_fpga(port_name):
    """Pings the FPGA UART bridge and preloads weights."""
    global _WEIGHTS_LOADED_KEY
    if not HAS_SERIAL:
        return "pyserial not installed."
    try:
        ser = serial.Serial(port=port_name, baudrate=DEFAULT_BAUD, timeout=1.5, write_timeout=1.5)
        ser.reset_input_buffer()
        ser.reset_output_buffer()

        # Ping 'V'
        ser.write(bytes([CMD_VERSION]))
        ser.flush()
        resp = ser.read(1)
        if len(resp) != 1 or resp[0] != 0x01:
            ser.close()
            return f"UNEXPECTED: Ping returned 0x{resp.hex() if resp else 'TIMEOUT'} (expected 0x01)"

        # Check status 'S'
        ser.write(bytes([CMD_STATUS]))
        ser.flush()
        st_resp = ser.read(1)
        st_byte = st_resp[0] if st_resp else 0

        # Upload weights
        payload = _active_payload()
        if payload is not None:
            upload_memory_bytes(ser, WEIGHT_BASE_ADDR, payload)
            _WEIGHTS_LOADED_KEY = (port_name, RUNTIME_ENGINE)
            ser.close()
            return f"CONNECTED & READY ({RUNTIME_ENGINE}): Tang Primer 20K on {port_name} (Status: 0x{st_byte:02X}, Weights: {len(payload)}B loaded at 0x20000)"
        else:
            ser.close()
            return f"CONNECTED ({RUNTIME_ENGINE}): Tang Primer 20K on {port_name} (Warning: hardware payload missing)"
    except Exception as e:
        return f"FAILED: {e}"


CUSTOM_CSS = """
/* Lock pen width and hide the brush size slider toolbar */
input[type="range"], .brush-size, [aria-label="Brush size"] {
    display: none !important;
}
"""


# ---------------------------------------------------------------------------
# Deterministic self-test bitmap (terminal-only baseline, hidden from the demo UI)
#
# A single 5x7 digit bitmap (0/1 only, no font dependency) upscaled x4 and
# centred in the 28x28 network input. Enough to A/B two bitstreams (RNE vs
# trunc); --save-results dumps the logits. See build_selftest_input().
#
# Note: on this W4A8 model RNE and trunc bitstreams legitimately produce the
# same output on almost every input - the Cast rounds the integer to FP8 and
# then multiplies by the runtime scale (a second rounding), which absorbs the
# difference, and the FP8 Linear accumulation absorbs the rest. Identical
# self-test results across builds are therefore expected, not a flash failure.
# ---------------------------------------------------------------------------

# A single 5x7 bitmap digit ('3'), upscaled x4 and centred in the 28x28 network
# input. One deterministic vector is enough to A/B two bitstreams (RNE vs trunc).
_SELFTEST_LABEL = 3
_SELFTEST_BITMAP = [".###.", "#...#", "....#", "..##.", "....#", "....#", ".###."]


def build_selftest_input():
    """Builds the deterministic self-test vector: (label, 28x28 uint8, raw 784 bytes)."""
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
    """
    Single-bitmap baseline: NumPy reference vs FPGA on a deterministic '3'.

    Prints to the terminal only (the Gradio end-user never sees it). With an
    FPGA answering, the weights are uploaded once, which also pre-warms the UI.
    Returns the responsive port (or None).
    """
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

# --- Gradio User Interface ---
def create_demo():
    """Builds the Gradio UI. The default port reacts to --port/auto-detection."""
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
            # Column 1: Canvas & Hardware Connection Controls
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

            # Column 2: Side-by-Side FPGA vs NumPy outputs + Link Status below
            with gr.Column(scale=7):
                with gr.Row():
                    # Sub-column: Tang Primer 20K Physical Hardware Output
                    with gr.Column(scale=1):
                        gr.Markdown("### Tang Primer 20K (Physical FPGA)")
                        hw_label = gr.Label(label="FPGA Confidence Scores", num_top_classes=3)
                        hw_info = gr.Textbox(label="Hardware Telemetry", interactive=False)

                    # Sub-column: NumPy Reference Output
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

        # Event handlers
        canvas.change(
            fn=classify_digit,
            inputs=[canvas, port_input],
            outputs=[hw_label, hw_info, sw_label, sw_info]
        )
        init_btn.click(fn=test_or_initialize_fpga, inputs=[port_input], outputs=[conn_status])

    return demo


def main():
    global RUNTIME_PORT, RUNTIME_ENGINE
    parser = argparse.ArgumentParser(
        description="SpinalML MNIST demo: Tang Primer 20K hardware vs NumPy reference."
    )
    parser.add_argument("--selftest-only", action="store_true",
                        help="Run the deterministic bitmap baseline and exit (no Gradio)")
    parser.add_argument("--no-selftest", action="store_true",
                        help="Skip the terminal baseline entirely")
    parser.add_argument("--port", default=None,
                        help=f"UART port for the baseline and the UI default (default: {DEFAULT_PORT})")
    parser.add_argument("--engine", choices=["folded", "dataflow"], default="folded",
                        help="Bitstream engine mode: 'folded' (MnistFolded I8, default) or 'dataflow' (legacy FP8)")
    parser.add_argument("--save-results", default=None, metavar="JSON",
                        help="Write baseline logits/predictions (use it to A/B two bitstreams)")
    args = parser.parse_args()
    RUNTIME_ENGINE = args.engine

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
