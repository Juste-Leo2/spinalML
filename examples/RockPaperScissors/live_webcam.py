# Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

"""Live webcam Rock-Paper-Scissors + bounding box demo (Tang Primer 20K FPGA or ORT INT8)."""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np

from model import BOX_SCALE, CLASSES, IMG_SIZE, decode_prediction, preprocess_gray_64


ROOT = Path(__file__).resolve().parent
CMD_CSR_WRITE = 0x43
CMD_MEM_WRITE = 0x57
CMD_READ_LOGITS = 0x52
CMD_VERSION = 0x56

BOX_COLORS = {
    1: (0, 165, 255),   # rock -> orange
    2: (60, 220, 60),   # paper -> green
    3: (255, 160, 40),  # scissors -> blue-cyan
}


def _resolve_input_scale(bundle_dir: Path, cfg: dict) -> Optional[float]:
    cfg_scale = float(cfg.get("io", {}).get("input", {}).get("scale", 1.0))
    if cfg_scale > 0.0 and abs(cfg_scale - 1.0) > 1e-12:
        return cfg_scale
    params_files = sorted(bundle_dir.glob("*.params.json"))
    if params_files:
        params = json.loads(params_files[0].read_text(encoding="utf-8"))
        ps = params.get("input_scale")
        if ps is not None and float(ps) > 0.0:
            return float(ps)
    return None


class FpgaUartClient:
    """Persistent high-speed UART link matching SpinalML config.json."""

    def __init__(self, bundle_dir: Path, port: str, baud_override: Optional[int] = None):
        import serial  # type: ignore

        cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
        mem = cfg["memory"]
        self.img_base = int(mem["img_base_addr"], 16)
        self.weight_base = int(mem["weight_base_addr"], 16)
        self.axi_bytes = max(1, int(mem.get("axi_data_bits", 128)) // 8)
        self.out_count = int(cfg["io"]["output"]["bytes"])
        self.out_scale = float(cfg["io"]["output"]["scale"])
        self.in_scale = _resolve_input_scale(bundle_dir, cfg)
        self.baud = int(baud_override if baud_override is not None else cfg["uart"]["baudrate"])
        blob_name = cfg["artifacts"].get("model") or cfg["artifacts"]["weights"]
        weights_blob = (bundle_dir / blob_name).read_bytes()

        self.ser = serial.Serial(port=port, baudrate=self.baud, timeout=2.0, write_timeout=2.0)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        self.ser.write(bytes([CMD_VERSION]))
        self.ser.flush()
        ver = self.ser.read(1)
        if len(ver) != 1 or ver[0] != 0x01:
            self.ser.close()
            raise ConnectionError(f"FPGA did not answer protocol v1 on {port} @ {self.baud}")

        in_scale_msg = f"{self.in_scale:.6g}" if self.in_scale is not None else "raw"
        print(f"[FPGA] Connected on {port} @ {self.baud} baud (in_scale={in_scale_msg}), uploading weights ({len(weights_blob)} B)...")
        self._write_mem(self.weight_base, weights_blob)
        print("[FPGA] Ready.")

    def _write_mem(self, addr: int, data: bytes) -> None:
        if self.axi_bytes > 1 and (len(data) % self.axi_bytes) != 0:
            data = data + (b"\x00" * (self.axi_bytes - (len(data) % self.axi_bytes)))
        pkt = bytes([CMD_MEM_WRITE]) + struct.pack("<II", addr, len(data)) + data
        total = len(pkt)
        show_progress = total > 65536
        for i in range(0, total, 4096):
            self.ser.write(pkt[i:i + 4096])
            if show_progress and ((i // 4096) % 64 == 0 or i + 4096 >= total):
                pct = min(100, int(100 * (i + 4096) / total))
                print(f"\r[FPGA] Uploading weights: {pct:3d}%", end="", flush=True)
        if show_progress:
            print()
        self.ser.flush()

    def infer(self, img_i8: np.ndarray, x_f32: Optional[np.ndarray] = None) -> np.ndarray:
        if self.in_scale is not None and x_f32 is not None:
            img_i8 = np.clip(np.rint(x_f32[0] / self.in_scale), -128, 127).astype(np.int8)
        self._write_mem(self.img_base, img_i8.tobytes())
        cmds = bytearray()
        for csr_addr, val in ((0x08, self.img_base), (0x0C, self.weight_base), (0x00, 0x01)):
            cmds.extend(bytes([CMD_CSR_WRITE]) + struct.pack("<II", csr_addr, val))
        cmds.append(CMD_READ_LOGITS)
        self.ser.write(cmds)
        self.ser.flush()

        raw = self.ser.read(self.out_count)
        if len(raw) != self.out_count:
            raise TimeoutError(f"Expected {self.out_count} output bytes, got {len(raw)}")
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32) * self.out_scale

    def close(self) -> None:
        if self.ser.is_open:
            self.ser.close()


def _load_onnx_sim(onnx_path: Path):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def _infer(x_f32: np.ndarray) -> np.ndarray:
        return sess.run(None, {in_name: x_f32[None, ...]})[0][0]

    return _infer


def _save_mp4(frames_bgr: List[np.ndarray], timestamps: List[float], out_path: Path) -> None:
    if len(frames_bgr) < 2:
        print("[MP4] Not enough frames recorded (< 2); skipping.")
        return
    total_dt = max(0.2, timestamps[-1] - timestamps[0])
    actual_fps = max(1.0, min(60.0, (len(frames_bgr) - 1) / total_dt))
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, actual_fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 VideoWriter for {out_path}")
    try:
        for frame in frames_bgr:
            writer.write(frame)
    finally:
        writer.release()
    print(f"[MP4] Saved {len(frames_bgr)} frames @ {actual_fps:.2f} FPS -> {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live webcam Rock-Paper-Scissors demo.")
    ap.add_argument("--fpga", default=None, help="Serial port (e.g. COM4) to run on Tang Primer 20K")
    ap.add_argument("--onnx", type=Path, default=None, help="ONNX model path (default: rps_int8.onnx when offline)")
    ap.add_argument("--bundle", type=Path, default=ROOT, help="Directory containing config.json + weights.bin")
    ap.add_argument("--baud", type=int, default=None, help="Override UART baudrate")
    ap.add_argument("--camera", default="0", help="OpenCV camera index (e.g. 0, 1) or stream URL")
    ap.add_argument("--conf", type=float, default=0.45, help="Confidence threshold for hand detection")
    ap.add_argument("--no-crop-square", action="store_true", help="Disable center 1:1 crop before 64x64 resize")
    ap.add_argument("--record-mp4", action="store_true", help="Start recording MP4 automatically on launch")
    ap.add_argument("--mp4-out", type=Path, default=ROOT / "demo.mp4", help="Output path when recording MP4")
    args = ap.parse_args()

    fpga_client: Optional[FpgaUartClient] = None
    if args.fpga:
        fpga_client = FpgaUartClient(args.bundle, args.fpga, args.baud)
        backend_name = f"Tang Primer 20K DDR3 ({args.fpga})"
        infer_fn = lambda q_i8, x_f32: fpga_client.infer(q_i8, x_f32)
    else:
        onnx_path = args.onnx if args.onnx is not None else (ROOT / "rps_int8.onnx")
        onnx_fn = _load_onnx_sim(onnx_path)
        backend_name = f"ONNX Runtime ({onnx_path.name})"
        infer_fn = lambda _q, x_f32: onnx_fn(x_f32)

    cam_src = int(args.camera) if str(args.camera).isdigit() else str(args.camera)
    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source {cam_src!r}")

    rec_mp4 = bool(args.record_mp4)
    rec_frames: List[np.ndarray] = []
    rec_times: List[float] = []
    if rec_mp4:
        print(f"[MP4] Auto-recording started -> {args.mp4_out} (press R or Q/Esc to stop and save)...")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_crop_square:
                h, w = frame.shape[:2]
                side = min(h, w)
                y0, x0 = (h - side) // 2, (w - side) // 2
                frame = frame[y0:y0 + side, x0:x0 + side]

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            q_i8, x_f32 = preprocess_gray_64(small)

            t0 = time.perf_counter()
            raw_out = infer_fn(q_i8, x_f32)
            rtt_ms = (time.perf_counter() - t0) * 1000.0

            cls_idx, name, conf, box = decode_prediction(raw_out, conf_thresh=args.conf)
            fh, fw = frame.shape[:2]
            if box is not None:
                cx, cy, bw, bh = box
                x1 = int(np.clip((cx - bw / 2) * fw, 0, fw - 1))
                y1 = int(np.clip((cy - bh / 2) * fh, 0, fh - 1))
                x2 = int(np.clip((cx + bw / 2) * fw, 0, fw - 1))
                y2 = int(np.clip((cy + bh / 2) * fh, 0, fh - 1))
                color = BOX_COLORS.get(cls_idx, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, f"{name.upper()} ({conf*100:.0f}%)", (x1, max(24, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
            else:
                cv2.putText(frame, f"{name} ({conf*100:.0f}%)", (14, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)

            cv2.putText(frame, f"{backend_name} | {rtt_ms:.1f} ms ({1000.0/max(rtt_ms, 0.1):.1f} FPS)",
                        (14, fh - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

            prev = cv2.cvtColor(cv2.resize(small, (128, 128), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            frame[8:136, fw - 136:fw - 8] = prev

            disp = cv2.resize(frame, (800, 800), interpolation=cv2.INTER_AREA) if max(fh, fw) > 800 else frame
            if rec_mp4:
                rec_frames.append(disp.copy())
                rec_times.append(time.perf_counter())
                cv2.circle(disp, (24, 24), 10, (40, 40, 255), -1)

            cv2.imshow("SpinalML Rock-Paper-Scissors (64x64 I8)", disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("r"), ord("R")):
                if not rec_mp4:
                    rec_frames.clear()
                    rec_times.clear()
                    rec_mp4 = True
                    print("[MP4] Recording started (press R again to save)...")
                else:
                    rec_mp4 = False
                    _save_mp4(rec_frames, rec_times, args.mp4_out)
                    rec_frames.clear()
                    rec_times.clear()
    finally:
        if rec_mp4 and rec_frames:
            _save_mp4(rec_frames, rec_times, args.mp4_out)
        cap.release()
        cv2.destroyAllWindows()
        if fpga_client is not None:
            fpga_client.close()


if __name__ == "__main__":
    main()
