"""Heat shield inspection station: image in, OK / NG / REIMAGE verdict out.

Runs the trained YOLOv8s defect detector the same way it was evaluated:
grayscale, CLAHE (clip 2.0, 8x8 grid), overlapping 640 x 640 tiles with
stride 512, then one verdict for the whole part.

    OK       no defect found at or above the confidence threshold
    NG       at least one defect found (the part is rejected)
    REIMAGE  the image is too dark, too bright or too blurred to judge

Examples
    python deploy/inspect_part.py --weights models/best.pt --source part.png
    python deploy/inspect_part.py --weights models/best.pt --source images/
    python deploy/inspect_part.py --weights models/best.pt --source 0 --show
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in full-image pixels


@dataclass
class Result:
    part_id: str
    verdict: str
    reason: str
    detections: list[Detection] = field(default_factory=list)
    ms: float = 0.0


def load_config(path: Path | None) -> dict:
    cfg = {
        "conf": 0.02, "iou": 0.5, "tile": 640, "stride": 512,
        "clahe_clip": 2.0, "clahe_grid": 8,
        "min_brightness": 10, "max_brightness": 235, "min_sharpness": 15.0,
        "log_csv": "logs/inspections.csv", "plc": None,
    }
    if path and path.exists():
        cfg.update(yaml.safe_load(path.read_text()) or {})
    return cfg


def preprocess(img: np.ndarray, cfg: dict) -> np.ndarray:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=cfg["clahe_clip"], tileGridSize=(cfg["clahe_grid"],) * 2)
    return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)


def quality_problem(img: np.ndarray, cfg: dict) -> str | None:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if mean < cfg["min_brightness"]:
        return f"too dark (mean {mean:.0f})"
    if mean > cfg["max_brightness"]:
        return f"too bright (mean {mean:.0f})"
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharp < cfg["min_sharpness"]:
        return f"blurred (sharpness {sharp:.1f})"
    return None


def tile_origins(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def nms(dets: list[Detection], iou: float) -> list[Detection]:
    """Merge duplicate boxes from overlapping tiles, per class."""
    keep: list[Detection] = []
    for name in {d.cls for d in dets}:
        group = [d for d in dets if d.cls == name]
        boxes = [[d.box[0], d.box[1], d.box[2] - d.box[0], d.box[3] - d.box[1]] for d in group]
        idx = cv2.dnn.NMSBoxes(boxes, [d.conf for d in group], 0.0, iou)
        keep += [group[i] for i in np.array(idx).flatten()]
    return sorted(keep, key=lambda d: -d.conf)


def inspect(model: YOLO, img: np.ndarray, part_id: str, cfg: dict) -> Result:
    t0 = time.perf_counter()
    problem = quality_problem(img, cfg)
    if problem:
        return Result(part_id, "REIMAGE", problem, ms=(time.perf_counter() - t0) * 1000)

    prep = preprocess(img, cfg)
    h, w = prep.shape[:2]
    t, s = cfg["tile"], cfg["stride"]
    crops, origins = [], []
    for y in tile_origins(h, t, s):
        for x in tile_origins(w, t, s):
            crops.append(prep[y:y + t, x:x + t])
            origins.append((x, y))

    dets: list[Detection] = []
    for res, (ox, oy) in zip(model.predict(crops, imgsz=t, conf=cfg["conf"], iou=cfg["iou"], verbose=False), origins):
        for b in res.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            dets.append(Detection(model.names[int(b.cls)], float(b.conf), (x1 + ox, y1 + oy, x2 + ox, y2 + oy)))
    dets = nms(dets, cfg["iou"])

    ms = (time.perf_counter() - t0) * 1000
    if dets:
        top = dets[0]
        return Result(part_id, "NG", f"{len(dets)} defect(s), top: {top.cls} {top.conf:.2f}", dets, ms)
    return Result(part_id, "OK", "no defects found", [], ms)


def log_result(r: Result, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "part_id", "verdict", "reason", "n_defects", "classes", "ms"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), r.part_id, r.verdict, r.reason,
                    len(r.detections), ";".join(sorted({d.cls for d in r.detections})), f"{r.ms:.0f}"])


def send_to_plc(r: Result, plc: dict | None) -> None:
    """Send one JSON line per part over TCP. Replace with Modbus/OPC UA for your PLC."""
    if not plc:
        return
    msg = json.dumps({"part_id": r.part_id, "verdict": r.verdict, "n_defects": len(r.detections)}) + "\n"
    try:
        with socket.create_connection((plc["host"], int(plc["port"])), timeout=2) as sock:
            sock.sendall(msg.encode())
    except OSError as exc:
        print(f"  PLC send failed: {exc}")


def draw(img: np.ndarray, r: Result) -> np.ndarray:
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for d in r.detections:
        cv2.rectangle(out, d.box[:2], d.box[2:], (0, 0, 255), 3)
        cv2.putText(out, f"{d.cls} {d.conf:.2f}", (d.box[0], max(20, d.box[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    colour = {"OK": (0, 180, 0), "NG": (0, 0, 255), "REIMAGE": (0, 200, 255)}[r.verdict]
    cv2.putText(out, r.verdict, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, colour, 6)
    return out


def handle(model, img, part_id, cfg, args) -> None:
    r = inspect(model, img, part_id, cfg)
    print(f"{r.part_id}: {r.verdict:8s} {r.reason}  ({r.ms:.0f} ms)")
    log_result(r, Path(cfg["log_csv"]))
    send_to_plc(r, cfg.get("plc"))
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_dir / f"{part_id}_{r.verdict}.jpg"), draw(img, r))
    if args.show:
        view = draw(img, r)
        scale = 1000 / max(view.shape[:2])
        cv2.imshow("Heat shield inspection", cv2.resize(view, None, fx=scale, fy=scale) if scale < 1 else view)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True, help="trained YOLO weights, e.g. models/best.pt")
    p.add_argument("--source", required=True, help="image file, folder of images, or camera index (0, 1, ...)")
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    p.add_argument("--save-dir", type=Path, default=None, help="write annotated images here")
    p.add_argument("--show", action="store_true", help="show a live window (camera: press SPACE to inspect, Q to quit)")
    args = p.parse_args()

    cfg = load_config(args.config)
    model = YOLO(str(args.weights))

    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open camera {args.source}")
        n = 0
        print("SPACE inspects the current frame, Q quits.")
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            cv2.imshow("Camera", cv2.resize(frame, None, fx=0.5, fy=0.5))
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                n += 1
                handle(model, frame, f"cam_{datetime.now():%Y%m%d_%H%M%S}_{n:04d}", cfg, args)
            elif key == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    src = Path(args.source)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMAGE_EXT) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"No images found in {src}")
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"{f.name}: could not read, skipped")
            continue
        handle(model, img, f.stem, cfg, args)
        if args.show:
            cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
