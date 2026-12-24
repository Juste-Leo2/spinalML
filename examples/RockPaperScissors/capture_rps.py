"""Interactive webcam dataset capture UI with buffered burst validation ([S] save, [X] discard)."""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np


ROOT = Path(__file__).resolve().parent
TASK_MODEL = ROOT / "hand_landmarker.task"
CUSTOM_DIR = ROOT / "data" / "custom"

CLASS_NAMES = {0: "empty", 1: "rock", 2: "paper", 3: "scissors"}
CLASS_COLORS = {
    0: (180, 180, 180),
    1: (0, 165, 255),
    2: (60, 220, 60),
    3: (255, 170, 40),
}
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _create_landmarker(conf: float = 0.45):
    if not TASK_MODEL.exists():
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        print(f"Downloading MediaPipe HandLandmarker model -> {TASK_MODEL}...")
        urllib.request.urlretrieve(url, str(TASK_MODEL))
    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(TASK_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=conf,
    )
    return vision.HandLandmarker.create_from_options(opts)


def _landmarks_to_bbox(lms, pad_frac: float = 0.14) -> Tuple[float, float, float, float]:
    xs = [float(lm.x) for lm in lms]
    ys = [float(lm.y) for lm in lms]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span_x = max(0.04, x_max - x_min)
    span_y = max(0.04, y_max - y_min)
    pad_x = span_x * pad_frac
    pad_y = span_y * pad_frac
    x1 = max(0.0, x_min - pad_x)
    y1 = max(0.0, y_min - pad_y)
    x2 = min(1.0, x_max + pad_x)
    y2 = min(1.0, y_max + pad_y)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, max(0.02, x2 - x1), max(0.02, y2 - y1))


def _count_existing() -> Dict[int, int]:
    counts: Dict[int, int] = {k: 0 for k in CLASS_NAMES}
    for k, cname in CLASS_NAMES.items():
        d = CUSTOM_DIR / "images" / cname
        if d.exists():
            counts[k] = len(list(d.glob("*.jpg")))
    return counts


def _flush_burst(
    burst: List[Tuple[int, np.ndarray, Optional[Tuple[float, float, float, float]], int]],
    counts: Dict[int, int],
) -> int:
    """Writes buffered frames from the current burst onto disk and returns saved count."""
    saved = 0
    for cls_id, small_img, box, stamp in burst:
        cname = CLASS_NAMES[cls_id]
        (CUSTOM_DIR / "images" / cname).mkdir(parents=True, exist_ok=True)
        (CUSTOM_DIR / "labels" / cname).mkdir(parents=True, exist_ok=True)
        stem = f"{cname}_{counts[cls_id]:05d}_{stamp}"
        img_p = CUSTOM_DIR / "images" / cname / f"{stem}.jpg"
        lbl_p = CUSTOM_DIR / "labels" / cname / f"{stem}.txt"
        cv2.imwrite(str(img_p), small_img)
        if cls_id == 0 or box is None:
            lbl_p.write_text("", encoding="utf-8")
        else:
            cx, cy, bw, bh = box
            lbl_p.write_text(f"{cls_id - 1} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
        counts[cls_id] += 1
        saved += 1
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive RPS capture with buffered bursts ([S] save, [X] discard).")
    ap.add_argument("--camera", default="0", help="Camera index (e.g. 0) or stream URL")
    ap.add_argument("--no-crop-square", action="store_true", help="Disable center 1:1 crop")
    ap.add_argument("--target", type=int, default=200, help="Suggested target samples per hand class")
    ap.add_argument("--interval-ms", type=int, default=80, help="Minimum ms between captured frames (~12.5 FPS)")
    ap.add_argument("--conf", type=float, default=0.45, help="MediaPipe detection confidence")
    args = ap.parse_args()

    counts = _count_existing()
    pending_burst: List[Tuple[int, np.ndarray, Optional[Tuple[float, float, float, float]], int]] = []

    det = _create_landmarker(conf=args.conf)
    cam_src = int(args.camera) if str(args.camera).isdigit() else str(args.camera)
    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {cam_src!r}")

    active_cls: Optional[int] = None
    recording = False
    last_save_t = 0.0
    flash_msg = ""
    flash_until = 0.0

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

            fh, fw = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = det.detect(mp_img)

            lms = res.hand_landmarks[0] if res.hand_landmarks else None
            box = _landmarks_to_bbox(lms) if lms is not None else None

            now = time.perf_counter()
            captured_tick = False
            status_note = ""

            if recording and active_cls is not None:
                if active_cls == 0:
                    if box is not None:
                        status_note = "Hand detected -> remove hand for EMPTY!"
                    elif (now - last_save_t) * 1000.0 >= args.interval_ms:
                        small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                        pending_burst.append((0, small, None, int(time.time() * 1000)))
                        last_save_t = now
                        captured_tick = True
                else:
                    if box is None:
                        status_note = "No hand detected by MediaPipe..."
                    elif (now - last_save_t) * 1000.0 >= args.interval_ms:
                        small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                        pending_burst.append((active_cls, small, box, int(time.time() * 1000)))
                        last_save_t = now
                        captured_tick = True

            disp = cv2.resize(frame, (800, 800), interpolation=cv2.INTER_AREA) if max(fh, fw) > 800 else frame.copy()
            dh, dw = disp.shape[:2]

            if lms is not None and box is not None:
                pts = [(int(lm.x * dw), int(lm.y * dh)) for lm in lms]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(disp, pts[a], pts[b], (0, 255, 180), 2)
                for px, py in pts:
                    cv2.circle(disp, (px, py), 4, (255, 255, 255), -1)
                cx, cy, bw, bh = box
                x1, y1 = int((cx - bw / 2) * dw), int((cy - bh / 2) * dh)
                x2, y2 = int((cx + bw / 2) * dw), int((cy + bh / 2) * dh)
                bcol = CLASS_COLORS.get(active_cls or 2, (60, 220, 60))
                cv2.rectangle(disp, (x1, y1), (x2, y2), bcol, 3)

            # Top HUD bar
            cv2.rectangle(disp, (0, 0), (dw, 114), (22, 24, 28), -1)
            if recording and active_cls is not None:
                banner = f"REC [{active_cls} {CLASS_NAMES[active_cls].upper()}] | Buffered burst: +{len(pending_burst)}"
                banner_col = (50, 70, 255)
                if captured_tick:
                    cv2.circle(disp, (dw - 28, 30), 11, (40, 40, 255), -1)
            elif len(pending_burst) > 0 and active_cls is not None:
                banner = f"PAUSE [{CLASS_NAMES[active_cls].upper()}] | +{len(pending_burst)} ready -> [S] Save / [X] Discard"
                banner_col = (0, 210, 255)
            else:
                banner = "READY: press 1 (Rock), 2 (Paper), 3 (Scissors) [0 Empty]"
                banner_col = (220, 220, 220)

            cv2.putText(disp, banner, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_col, 2)
            cnt_line = (
                f"Saved -> Rock: {counts[1]}/{args.target}  |  "
                f"Paper: {counts[2]}/{args.target}  |  "
                f"Scissors: {counts[3]}/{args.target}"
                + (f"  |  Empty: {counts[0]}" if counts[0] > 0 else "")
            )
            cv2.putText(disp, cnt_line, (14, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 2)

            if now < flash_until and flash_msg:
                help_line, help_col = flash_msg, (80, 255, 120)
            elif status_note:
                help_line, help_col = status_note, (0, 140, 255)
            else:
                help_line = "S: Save burst | X: Discard burst | SPACE: Pause | Q/Esc: Quit"
                help_col = (150, 200, 255)
            cv2.putText(disp, help_line, (14, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.52, help_col, 1)

            cv2.imshow("SpinalML - Capture Rock-Paper-Scissors", disp)
            key = cv2.waitKey(1) & 0xFF
            azerty_map = {ord("&"): 1, 0xE9: 2, ord('"'): 3, 0xE0: 0}
            chosen = None
            if key in (ord("1"), ord("2"), ord("3"), ord("0")):
                chosen = int(chr(key))
            elif key in azerty_map:
                chosen = azerty_map[key]

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                if pending_burst:
                    n = _flush_burst(pending_burst, counts)
                    cname = CLASS_NAMES[pending_burst[0][0]].upper()
                    pending_burst.clear()
                    recording = False
                    active_cls = None
                    flash_msg = f"Saved {cname} burst (+{n} images)!"
                    flash_until = now + 2.5
                else:
                    flash_msg = "No buffered burst to save."
                    flash_until = now + 1.5
            elif key in (ord("x"), ord("X"), 8):
                if pending_burst:
                    n = len(pending_burst)
                    pending_burst.clear()
                    recording = False
                    active_cls = None
                    flash_msg = f"Discarded burst (-{n} images)."
                    flash_until = now + 2.0
            elif key == ord(" "):
                if active_cls is not None:
                    recording = not recording
            elif chosen is not None:
                if pending_burst and active_cls != chosen:
                    recording = False
                    flash_msg = "Press S (Save) or X (Discard) on current burst first!"
                    flash_until = now + 2.5
                else:
                    active_cls = chosen
                    recording = True
    finally:
        cap.release()
        cv2.destroyAllWindows()
        det.close()
        if pending_burst:
            print(f"[INFO] Discarded {len(pending_burst)} unsaved frames in memory (press S to save).")
        print("\nSaved images:", {CLASS_NAMES[k]: v for k, v in counts.items()})


if __name__ == "__main__":
    main()
