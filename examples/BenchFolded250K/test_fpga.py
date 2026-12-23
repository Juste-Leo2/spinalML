#!/usr/bin/env python3
# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""
On-board Tang Primer 20K DDR3 verification script for BenchFolded250K (~250 KiB I8).

Uploads weights.bin once over UART (default 115200 baud, ~22 s), runs inference
on the FPGA, and compares the 16 int8 outputs bit-exactly against a NumPy replica.

Usage:
  python examples/BenchFolded250K/test_fpga.py --check-only
  python examples/BenchFolded250K/test_fpga.py --port COM8
  python examples/BenchFolded250K/test_fpga.py --port COM8 --repeat 5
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

CMD_CSR_WRITE   = 0x43  # 'C'
CMD_MEM_WRITE   = 0x57  # 'W'
CMD_READ_LOGITS = 0x52  # 'R'
CMD_STATUS      = 0x53  # 'S'
CMD_VERSION     = 0x56  # 'V'

STATUS_BIT_ACC_DONE = 2
STATUS_BIT_ACC_BUSY = 1

HERE = Path(__file__).parent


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


def wrap_i8(x: np.ndarray) -> np.ndarray:
    return ((x.astype(np.int32) + 128) & 0xFF) - 128


# Hardware geometry matching examples/BenchFolded250K/Model.scala (EngineConfig.GemmFolded.tang20kCompact)
LAYER_GEOMS = {
    0:  dict(is_linear=False, m_tot=36, n_tot=16,  in_c=4,   k_h=3, k_w=3),
    4:  dict(is_linear=True,  m_tot=1,  n_tot=256, in_c=144, k_h=1, k_w=1),
    6:  dict(is_linear=True,  m_tot=1,  n_tot=256, in_c=256, k_h=1, k_w=1),
    8:  dict(is_linear=True,  m_tot=1,  n_tot=256, in_c=256, k_h=1, k_w=1),
    10: dict(is_linear=True,  m_tot=1,  n_tot=256, in_c=256, k_h=1, k_w=1),
    12: dict(is_linear=True,  m_tot=1,  n_tot=16,  in_c=256, k_h=1, k_w=1),
}


def unpack_weights_bin(blob: bytes, meta: dict) -> dict:
    """Unpack tiled I8 weights (and verify bias/scale offsets) directly from weights.bin."""
    mac_n, mac_k = 4, 4
    max_m, max_n, max_ck = 32, 32, 16
    word_bytes = mac_n * mac_k  # I8
    axi_bytes = 16              # 128-bit AXI4

    def align_up(v: int, a: int) -> int:
        return ((v + a - 1) // a) * a

    layers = {}
    ddr_off = 0
    for entry in meta["layers"]:
        idx = entry["idx"]
        g = LAYER_GEOMS[idx]
        m_tot, n_tot, in_c, k_h, k_w = g["m_tot"], g["n_tot"], g["in_c"], g["k_h"], g["k_w"]
        c_chunks = (in_c + mac_k - 1) // mac_k
        total_chunks = k_h * k_w * c_chunks
        k_tiles = (total_chunks + max_ck - 1) // max_ck
        stride_k = in_c if g["is_linear"] else (k_h * k_w * in_c)

        w_mat = np.zeros((n_tot, stride_k), dtype=np.int8)
        for n_start in range(0, n_tot, max_n):
            cur_n = min(n_tot - n_start, max_n)
            n_grps = (cur_n + mac_n - 1) // mac_n
            for _m_start in range(0, m_tot, max_m):
                for kt in range(k_tiles):
                    k_off = kt * max_ck
                    cur_ck = min(total_chunks - k_off, max_ck)
                    cur = ddr_off
                    for ng in range(n_grps):
                        for kc in range(cur_ck):
                            kc_g = k_off + kc
                            for n in range(mac_n):
                                out_col = n_start + ng * mac_n + n
                                if out_col < n_start + cur_n:
                                    for k in range(mac_k):
                                        if g["is_linear"]:
                                            k_raw = kc_g * mac_k + k
                                            if k_raw < in_c:
                                                w_mat[out_col, k_raw] = np.int8(struct.unpack_from("b", blob, cur + n * mac_k + k)[0])
                                        else:
                                            tap = kc_g // c_chunks
                                            cc = kc_g % c_chunks
                                            ch = cc * mac_k + k
                                            if ch < in_c and tap < k_h * k_w:
                                                w_mat[out_col, tap * in_c + ch] = np.int8(struct.unpack_from("b", blob, cur + n * mac_k + k)[0])
                            cur += word_bytes
                    w_aligned = align_up(n_grps * cur_ck * word_bytes, axi_bytes)
                    bs_aligned = align_up(cur_n * 8, axi_bytes)
                    ddr_off += w_aligned + bs_aligned

        layers[idx] = {
            "w": w_mat.reshape(-1).astype(np.int64),
            "b": np.array(entry["biases"], dtype=np.int64),
            "m": np.array(entry["muls"], dtype=np.int64),
            "shift": int(entry["shift"]),
        }
    return layers


def load_model_data():
    meta = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    weights_bin = (HERE / "weights.bin").read_bytes()
    layers = unpack_weights_bin(weights_bin, meta)
    return meta, layers, weights_bin


def numpy_forward(x_flat: np.ndarray, layers: dict) -> np.ndarray:
    """Bit-exact NumPy replica of examples.BenchFolded250K.Model."""
    x = x_flat.reshape(8, 8, 4).astype(np.int64)

    # L0: Conv2D(4, 16, k=3) + L1: fused ReLU
    p0 = layers[0]
    w0 = p0["w"].reshape(16, 3, 3, 4)
    conv = np.zeros((6, 6, 16), dtype=np.int32)
    for y in range(6):
        for xx in range(6):
            patch = x[y : y + 3, xx : xx + 3, :]  # (3,3,4)
            acc = np.tensordot(w0, patch, axes=([1, 2, 3], [0, 1, 2])) + p0["b"]
            q = clamp_i8(rne_shift_array(acc * p0["m"], p0["shift"]))
            conv[y, xx, :] = np.maximum(0, q)

    # L2: MaxPool2D(2, 2) + L3: Flatten -> (144,)
    pool = conv.reshape(3, 2, 3, 2, 16).max(axis=(1, 3)).reshape(144).astype(np.int64)

    def linear(vec: np.ndarray, idx: int, out_n: int, relu: bool) -> np.ndarray:
        p = layers[idx]
        w = p["w"].reshape(out_n, vec.shape[0])
        acc = (w @ vec) + p["b"]
        q = clamp_i8(rne_shift_array(acc * p["m"], p["shift"]))
        return np.maximum(0, q) if relu else q

    h6  = linear(pool, 4,  256, relu=True).astype(np.int64)
    h8  = linear(h6,   6,  256, relu=True).astype(np.int64)
    h9  = linear(h8,   8,  256, relu=False).astype(np.int64)
    h10 = wrap_i8(h6 + h9).astype(np.int64)
    h12 = linear(h10,  10, 256, relu=True).astype(np.int64)
    out = linear(h12,  12, 16,  relu=False)
    return out


def uart_write_mem(ser, addr: int, data: bytes, show_progress: bool = False):
    assert len(data) % 16 == 0, f"Length must be multiple of 16 bytes for 128-bit AXI, got {len(data)}"
    header = bytes([CMD_MEM_WRITE]) + struct.pack("<II", addr, len(data))
    ser.write(header)
    ser.flush()

    chunk = 256
    t0 = time.monotonic()
    total = len(data)
    for i in range(0, total, chunk):
        ser.write(data[i : i + chunk])
        ser.flush()
        time.sleep(0.001)
        if show_progress and ((i // chunk) % 64 == 0 or i + chunk >= total):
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


def run_fpga_once(ser, img_i8: np.ndarray, img_base: int, weight_base: int, out_count: int) -> tuple[np.ndarray, float]:
    raw_in = img_i8.astype(np.int8).tobytes()
    assert len(raw_in) % 16 == 0
    uart_write_mem(ser, img_base, raw_in, show_progress=False)

    uart_write_csr(ser, 0x08, img_base)
    uart_write_csr(ser, 0x0C, weight_base)
    t0 = time.monotonic()
    uart_write_csr(ser, 0x00, 1)

    # Wait for inference done (or output valid bit 3)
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


def main():
    default_port = "COM8" if sys.platform == "win32" else "/dev/ttyUSB0"
    ap = argparse.ArgumentParser(description="Verify BenchFolded250K on Tang Primer 20K DDR3 vs NumPy")
    ap.add_argument("--port", default=default_port, help=f"Serial port (default: {default_port})")
    ap.add_argument("--baud", type=int, default=None, help="UART baudrate (default: from config.json or 115200)")
    ap.add_argument("--repeat", type=int, default=1, help="Number of inferences (1st uses golden input, next are random)")
    ap.add_argument("--check-only", action="store_true", help="Only verify NumPy replica against Scala golden offline")
    args = ap.parse_args()

    meta, layers, weights_bin = load_model_data()
    baudrate = int(args.baud if args.baud is not None else meta.get("baud", 115200))
    x0 = np.array(meta["input"], dtype=np.int8)
    scala_golden = np.array(meta["golden"], dtype=np.int32)
    np_out = numpy_forward(x0, layers)

    print(f"[INFO] weights.bin={len(weights_bin)} B ({len(weights_bin)/1024:.1f} KiB), "
          f"passes={meta['totalPasses']}, sramAWords={meta['sramAWords']}, spill={meta['totalSpillBytes']} B")
    print(f"[REF ] Scala golden: {scala_golden.tolist()}")
    print(f"[REF ] NumPy golden: {np_out.tolist()}")
    if not np.array_equal(np_out, scala_golden):
        print("[FAIL] NumPy replica does not match Scala golden!")
        return 1
    print("[OK  ] NumPy replica matches Scala golden bit-exact (0 diff).")

    if args.check_only:
        return 0

    if not HAS_SERIAL:
        print("[ERROR] pyserial is not installed (pip install pyserial).")
        return 2

    img_base = int(meta["imgBase"], 16)
    weight_base = int(meta["weightBase"], 16)
    out_count = int(np.prod(meta["outputShape"]))

    with serial.Serial(port=args.port, baudrate=baudrate, timeout=2.0, write_timeout=2.0) as ser:
        ser.reset_input_buffer()
        ser.reset_output_buffer()

        ser.write(bytes([CMD_VERSION]))
        ser.flush()
        v = ser.read(1)
        if len(v) != 1 or v[0] != 0x01:
            print(f"[ERROR] FPGA did not reply with protocol v1 on {args.port} @ {baudrate} (got {v!r})")
            return 2
        print(f"[OK  ] Connected to FPGA on {args.port} @ {baudrate} baud (proto v{v[0]}).")

        uart_write_mem(ser, weight_base, weights_bin, show_progress=True)

        rng = np.random.default_rng(0x1234)
        ok_all = True
        for i in range(args.repeat):
            inp = x0 if i == 0 else rng.integers(-16, 16, size=x0.shape, dtype=np.int8)
            exp = np_out if i == 0 else numpy_forward(inp, layers)
            got, ms = run_fpga_once(ser, inp, img_base, weight_base, out_count)
            diff = np.abs(got - exp)
            max_diff = int(diff.max())
            status = "PASS" if max_diff == 0 else "FAIL"
            print(f"[{status}] run {i}: max_diff={max_diff} (wall+poll={ms:.1f} ms)")
            print(f"       exp={exp.tolist()}")
            print(f"       got={got.tolist()}")
            if max_diff != 0:
                ok_all = False
        return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
