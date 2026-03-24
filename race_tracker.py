#!/usr/bin/env python3
"""
Race Tracker
============
Detects cars in a race video, reads their race numbers, and records the exact
time each car crosses the vertical center line of the frame.

Output
------
- Annotated video with:
    - Green bounding box around each detected car
    - Yellow bounding box around each detected race number on the car
    - Cyan vertical center "finish" line
    - Red flash box + on-screen alert when a crossing is detected
    - Timestamp overlay in the top-left corner
- JSON file listing every crossing event with car number and time

Usage
-----
    python race_tracker.py <input_video> [options]

    python race_tracker.py race.mp4
    python race_tracker.py race.mp4 -o tracked.mp4 -j results.json
    python race_tracker.py race.mp4 --model yolo26m --conf 0.4 --debounce 3
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import Quartz
import Vision
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

# ── COCO vehicle class IDs ────────────────────────────────────────────────────
VEHICLE_CLASSES = [2, 3, 5, 7]   # car, motorcycle, bus, truck

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
COLOR_CAR          = (0, 220, 0)      # green   – car bounding box
COLOR_MASK         = (0, 180, 0)      # darker green – segmentation outline
COLOR_NUMBER       = (0, 220, 255)    # yellow  – race-number bounding box
COLOR_LINE         = (255, 220, 0)    # cyan    – center finish line
COLOR_CROSSING     = (0, 0, 255)      # red     – crossing flash
COLOR_TEXT_OVERLAY = (255, 255, 255)  # white   – HUD text
COLOR_TEXT_SHADOW  = (0, 0, 0)        # black   – text shadow


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_video_start_time(video_path: str) -> datetime | None:
    """
    Return the creation_time embedded in the video container (if any) as a
    timezone-aware datetime.  Falls back to None if ffprobe is not installed
    or the tag is absent.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                video_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            creation_time = data.get("format", {}).get("tags", {}).get("creation_time")
            if creation_time:
                # ISO-8601, e.g. "2024-06-15T14:32:01.000000Z"
                return datetime.fromisoformat(creation_time.replace("Z", "+00:00"))
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return None


def draw_text_with_shadow(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    font_scale: float = 0.55,
    thickness: int = 2,
    color: tuple = COLOR_TEXT_OVERLAY,
) -> None:
    """Draw text with a thin black shadow for readability on any background."""
    x, y = origin
    cv2.putText(frame, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, COLOR_TEXT_SHADOW, thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


# ── Core tracker ──────────────────────────────────────────────────────────────

class RaceTracker:
    """
    Parameters
    ----------
    video_path       : path to the input video file
    output_video     : where to write the annotated output video
    output_json      : where to write the crossings JSON
    model_name       : ultralytics YOLO model file / hub tag (auto-downloaded)
    conf_threshold   : minimum detection confidence to keep a box
    debounce_seconds : minimum gap (seconds) before the same car can register
                       another crossing – prevents repeated triggers while the
                       car is sitting on the line
    ocr_interval     : re-run OCR on a tracked car every this many frames;
                       between runs the last known number is reused
    """

    def __init__(
        self,
        video_path: str,
        output_video: str,
        output_json: str,
        model_name: str = "yolo26n-seg",
        conf_threshold: float = 0.35,
        debounce_seconds: float = 2.0,
        ocr_interval: int = 3,
        known_racers: list[str] | None = None,
    ) -> None:
        self.video_path       = video_path
        self.output_video     = output_video
        self.output_json      = output_json
        self.conf_threshold   = conf_threshold
        self.debounce_seconds = debounce_seconds
        self.ocr_interval     = ocr_interval
        # Normalise to a set of strings, or None if no constraint
        self.known_racers: set[str] | None = (
            {str(n) for n in known_racers} if known_racers else None
        )

        if self.known_racers:
            print(f"[init] Known racers: {sorted(self.known_racers, key=int)}")

        print(f"[init] Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        self.model.to("mps")

        print("[init] Setting up Apple Vision OCR (Neural Engine) …")
        # VNRecognizeTextRequest is reused across frames — creating it once avoids
        # repeated model-load overhead.
        self._ocr_request = Vision.VNRecognizeTextRequest.alloc().init()
        self._ocr_request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        self._ocr_request.setUsesLanguageCorrection_(False)

        # State per tracked ID
        # ocr_observations: accumulated OCR evidence → {tid: {number: [conf, conf, …]}}
        self.ocr_observations: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self.race_numbers:   dict[int, str]         = {}   # id → resolved best number
        self.number_bboxes:  dict[int, list | None]  = {}   # id → [x1,y1,x2,y2] in frame coords
        self.ocr_last_frame: dict[int, int]          = {}   # id → last frame OCR was run
        self.prev_center_x:  dict[int, float]        = {}   # id → previous frame center x
        self.prev_front_x:   dict[int, float]        = {}   # id → previous frame front edge x
        self.last_crossing:  dict[int, float]        = {}   # id → last crossing time (ms)

        # Crossing log
        self.crossings: list[dict] = []

    # ── Number resolution ─────────────────────────────────────────────────────

    def _resolve_number(self, tid: int) -> str | None:
        """
        Pick the best race number for a tracked car from accumulated OCR evidence.

        Scoring: sum of all confidences for each candidate (rewards both frequency
        and per-reading confidence equally).

        When known_racers is set, only candidates that appear in that list are
        considered.  If no candidate matches a known racer, fall back to the
        highest-scoring raw reading so the car still gets a label.
        """
        obs = self.ocr_observations.get(tid)
        if not obs:
            return None

        def score(num: str) -> float:
            return sum(obs[num])

        if self.known_racers:
            # Prefer readings that match a known racer number
            matched = {n: s for n, s in ((n, score(n)) for n in obs) if n in self.known_racers}
            if matched:
                return max(matched, key=matched.__getitem__)
            # No match yet – fall back to best raw reading (car is still unlabeled)

        return max(obs, key=score)

    # ── OCR ───────────────────────────────────────────────────────────────────

    @staticmethod
    def deskew_crop(image: np.ndarray, obb_pts: np.ndarray) -> np.ndarray:
        """
        Given a 4×2 array of OBB corner points (in image coordinates), warp the
        region into an upright rectangle.  Used when an OBB detector provides the
        angle of a number panel; PaddleOCR's angle classifier handles the rest.
        """
        pts = obb_pts.astype(np.float32)
        # Sort corners: top-left, top-right, bottom-right, bottom-left
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        order  = np.argsort(angles)   # CCW order starting from left
        pts    = pts[order]
        tl, bl, br, tr = pts[0], pts[1], pts[2], pts[3]

        w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))

        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        M   = cv2.getPerspectiveTransform(
            np.array([tl, tr, br, bl], dtype=np.float32), dst
        )
        return cv2.warpPerspective(image, M, (w, h))

    def _run_ocr(
        self,
        frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
    ) -> tuple[str | None, list[int] | None, float]:
        """
        Run Apple Vision OCR on the car crop (Neural Engine accelerated).
        Returns (number_string, bbox_in_frame, confidence) where bbox_in_frame
        is [x1, y1, x2, y2] relative to the full frame.
        Returns (None, None, 0.0) if nothing useful was found.

        Use deskew_crop() before calling this when an OBB detector provides an
        explicit rotation angle (e.g. from a fine-tuned yolo26n-obb model).
        """
        h, w = frame.shape[:2]
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, x2), min(h, y2)

        if cx2 - cx1 < 25 or cy2 - cy1 < 25:
            return None, None, 0.0

        crop = frame[cy1:cy2, cx1:cx2]

        # Upscale small crops so OCR works better
        scale = max(1, 80 // min(crop.shape[:2]))
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)

        crop_h, crop_w = crop.shape[:2]

        # Convert numpy BGR crop → CGImage for Vision
        rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        data = rgb.tobytes()
        cs   = Quartz.CGColorSpaceCreateDeviceRGB()
        provider = Quartz.CGDataProviderCreateWithData(None, data, len(data), None)
        cgimage  = Quartz.CGImageCreate(
            crop_w, crop_h, 8, 24, crop_w * 3, cs,
            Quartz.kCGBitmapByteOrderDefault, provider,
            None, False, Quartz.kCGRenderingIntentDefault,
        )

        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cgimage, {})
        handler.performRequests_error_([self._ocr_request], None)

        best_text, best_conf, best_bbox = None, 0.0, None
        for obs in self._ocr_request.results() or []:
            candidates = obs.topCandidates_(1)
            if not candidates:
                continue
            text = str(candidates[0].string())
            conf = float(candidates[0].confidence())
            digits = "".join(c for c in text if c.isdigit())
            if not digits or not (1 <= len(digits) <= 4):
                continue
            if conf > best_conf:
                best_text = digits
                best_conf = conf
                # Vision bbox: normalized, bottom-left origin → convert to pixels
                vb = obs.boundingBox()
                bx1 = int(vb.origin.x * crop_w / scale) + cx1
                by2 = int((1.0 - vb.origin.y) * crop_h / scale) + cy1
                bx2 = int((vb.origin.x + vb.size.width) * crop_w / scale) + cx1
                by1 = int((1.0 - vb.origin.y - vb.size.height) * crop_h / scale) + cy1
                best_bbox = [bx1, by1, bx2, by2]

        return best_text, best_bbox, best_conf

    # ── Time formatting ───────────────────────────────────────────────────────

    def _frame_time_str(self, frame_ms: float) -> str:
        if self._video_start_time is not None:
            abs_time = self._video_start_time + timedelta(milliseconds=frame_ms)
            return abs_time.isoformat()
        total_s = frame_ms / 1000.0
        h = int(total_s // 3600)
        m = int((total_s % 3600) // 60)
        s = total_s % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}"

    # ── Main processing loop ──────────────────────────────────────────────────

    def process(self) -> None:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            sys.exit(f"[error] Cannot open video: {self.video_path}")

        fps         = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mid_x       = frame_w // 2
        # Scale all drawing sizes relative to 1280-wide baseline so labels are
        # legible at any resolution (e.g. 4K gives ~3×, 1080p gives ~1.5×).
        s           = max(1.0, frame_w / 1280)

        self._video_start_time = get_video_start_time(self.video_path)
        if self._video_start_time:
            print(f"[info] Video wall-clock start: {self._video_start_time.isoformat()}")
        else:
            print("[info] No creation_time metadata found – using relative timestamps.")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.output_video, fourcc, fps, (frame_w, frame_h))

        print(f"[info] {frame_w}×{frame_h} @ {fps:.2f} fps  |  {total_frames} frames")
        print(f"[info] Center line at x={mid_x}")
        print("[info] Processing …\n")

        frame_idx = 0
        progress = tqdm(
            total=total_frames,
            unit="frame",
            dynamic_ncols=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_ms  = cap.get(cv2.CAP_PROP_POS_MSEC)
            time_str  = self._frame_time_str(frame_ms)

            # ── YOLO tracking ─────────────────────────────────────────────
            results = self.model.track(
                frame,
                persist=True,
                classes=VEHICLE_CLASSES,
                conf=self.conf_threshold,
                tracker="bytetrack.yaml",
                device="mps",
                verbose=False,
            )

            # ── Draw center finish line ────────────────────────────────────
            cv2.line(frame, (mid_x, 0), (mid_x, frame_h), COLOR_LINE, max(2, int(3 * s)))
            draw_text_with_shadow(frame, "FINISH LINE", (mid_x + int(8 * s), int(40 * s)),
                                  font_scale=1.5 * s, color=COLOR_LINE)

            # ── Timestamp HUD ─────────────────────────────────────────────
            draw_text_with_shadow(frame, time_str, (int(8 * s), frame_h - int(16 * s)),
                                  font_scale=1.2 * s)

            # ── Per-detection processing ───────────────────────────────────
            crossing_labels: list[str] = []

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                # masks.xy is a list of Nx2 polygon arrays, one per detection,
                # present only when a segmentation model (e.g. yolo26n-seg) is used.
                seg_masks = results[0].masks

                for i, box in enumerate(boxes):
                    if box.id is None:
                        continue

                    tid = int(box.id.item())
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                    center_x = (x1 + x2) / 2.0

                    # ── Front edge ────────────────────────────────────────────
                    # With a segmentation mask the leading edge is the actual
                    # foremost pixel of the car silhouette, not the bbox corner.
                    prev_cx = self.prev_center_x.get(tid, center_x)
                    moving_right = center_x >= prev_cx

                    mask_pts: np.ndarray | None = None
                    if seg_masks is not None and i < len(seg_masks.xy):
                        pts = seg_masks.xy[i]   # Nx2 float array in frame coords
                        if len(pts) > 0:
                            mask_pts = pts.astype(np.int32)
                            front_x = float(pts[:, 0].max() if moving_right else pts[:, 0].min())
                        else:
                            front_x = float(x2) if moving_right else float(x1)
                    else:
                        front_x = float(x2) if moving_right else float(x1)

                    # ── OCR (throttled) ───────────────────────────────────
                    last_ocr = self.ocr_last_frame.get(tid, -self.ocr_interval)
                    if frame_idx - last_ocr >= self.ocr_interval:
                        num, nbbox, conf = self._run_ocr(frame, x1, y1, x2, y2)
                        self.ocr_last_frame[tid] = frame_idx
                        if num is not None:
                            self.ocr_observations[tid][num].append(conf)
                            self.number_bboxes[tid] = nbbox
                        # Re-resolve best number from all accumulated evidence
                        resolved = self._resolve_number(tid)
                        if resolved:
                            self.race_numbers[tid] = resolved

                    display_name = self.race_numbers.get(tid) or f"#{tid}"

                    # ── Crossing detection (triggered by front edge) ──────
                    prev_front = self.prev_front_x.get(tid)
                    crossing_now = False
                    if prev_front is not None:
                        crossed = (prev_front < mid_x <= front_x) or \
                                  (prev_front > mid_x >= front_x)
                        if crossed:
                            last_cross_ms = self.last_crossing.get(tid, -1e9)
                            if frame_ms - last_cross_ms > self.debounce_seconds * 1000:
                                crossing_now = True
                                self.last_crossing[tid] = frame_ms
                                event = {
                                    "track_id":   tid,
                                    "race_number": display_name,
                                    "time":        time_str,
                                    "frame":       frame_idx,
                                    "center_x":   int(center_x),
                                    "center_y":   int((y1 + y2) / 2),
                                }
                                self.crossings.append(event)
                                crossing_labels.append(display_name)
                                tqdm.write(f"  [crossing] {display_name:>6}  frame={frame_idx:>6}  t={time_str}")

                    self.prev_center_x[tid] = center_x
                    self.prev_front_x[tid]  = front_x

                    # ── Draw car outline (mask polygon or bbox fallback) ──
                    box_color = COLOR_CROSSING if crossing_now else COLOR_CAR
                    box_thick = max(2, int(8 * s)) if crossing_now else max(2, int(4 * s))
                    if mask_pts is not None:
                        cv2.polylines(frame, [mask_pts], isClosed=True,
                                      color=COLOR_CROSSING if crossing_now else COLOR_MASK,
                                      thickness=box_thick)
                        label_x, label_y = int(mask_pts[:, 0].min()), int(mask_pts[:, 1].min())
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, box_thick)
                        label_x, label_y = x1, y1
                    draw_text_with_shadow(
                        frame, display_name, (label_x, label_y - int(10 * s)),
                        font_scale=1.6 * s, thickness=max(2, int(3 * s)), color=box_color,
                    )

                    # ── Draw race-number bounding box ─────────────────────
                    nbbox = self.number_bboxes.get(tid)
                    if nbbox:
                        nx1, ny1, nx2, ny2 = nbbox
                        cv2.rectangle(frame, (nx1, ny1), (nx2, ny2),
                                      COLOR_NUMBER, max(2, int(4 * s)))

            # ── Crossing alert overlay ─────────────────────────────────────
            for i, label in enumerate(crossing_labels):
                msg = f"CROSSING: {label}"
                draw_text_with_shadow(
                    frame, msg,
                    (int(8 * s), frame_h - int(60 * s) - i * int(60 * s)),
                    font_scale=2.0 * s, thickness=max(2, int(4 * s)), color=COLOR_CROSSING,
                )

            writer.write(frame)
            frame_idx += 1
            progress.update(1)

        cap.release()
        writer.release()
        progress.close()

        # ── Backfill race numbers ──────────────────────────────────────────────
        # A crossing may have been logged before OCR had enough frames to resolve
        # the number (e.g. the car crossed the line on its first appearance).
        # Now that the full video has been processed, update every crossing event
        # with the best number we ultimately identified for that track ID.
        for event in self.crossings:
            tid = event["track_id"]
            final = self._resolve_number(tid) or f"#{tid}"
            if event["race_number"] != final:
                tqdm.write(f"  [backfill] track {tid}: '{event['race_number']}' → '{final}'")
                event["race_number"] = final

        # ── Write JSON ────────────────────────────────────────────────────────
        output_data = {
            "video_file":        self.video_path,
            "video_start_time":  (
                self._video_start_time.isoformat()
                if self._video_start_time else None
            ),
            "fps":               fps,
            "total_frames":      frame_idx,
            "center_line_x":     mid_x,
            "crossings":         sorted(self.crossings, key=lambda e: e["frame"]),
        }
        with open(self.output_json, "w") as f:
            json.dump(output_data, f, indent=2)

        print(f"\n[done] Frames processed : {frame_idx}")
        print(f"[done] Total crossings  : {len(self.crossings)}")
        print(f"[done] Output video     : {self.output_video}")
        print(f"[done] Crossings JSON   : {self.output_json}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Race Tracker – detect cars and log finish-line crossings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input",
                   help="Input video file")
    p.add_argument("-o", "--output",
                   help="Output annotated video (default: <input>_tracked.mp4)")
    p.add_argument("-j", "--json",
                   help="Output JSON file (default: crossings.json)")
    p.add_argument("--model", default="yolo26n-seg",
                   help="Ultralytics YOLO model (auto-downloaded if needed). "
                        "Detection variants: yolo26n, yolo26s, yolo26m, yolo26l, yolo26x. "
                        "Segmentation variants (more precise front edge): "
                        "yolo26n-seg, yolo26s-seg, yolo26m-seg.")
    p.add_argument("--conf", type=float, default=0.35,
                   help="Detection confidence threshold (0–1)")
    p.add_argument("--debounce", type=float, default=2.0,
                   help="Minimum seconds between crossings for the same car")
    p.add_argument("--ocr-interval", type=int, default=15,
                   help="Re-run OCR every N frames per tracked car")
    p.add_argument("--racers", nargs="+", metavar="NUMBER",
                   help="Known racer numbers on the track (e.g. --racers 1 5 12 42). "
                        "When provided, OCR readings are matched against this list; "
                        "the most frequently and confidently seen matching number wins.")
    return p


def main() -> None:
    args = build_parser().parse_args()

    input_path = args.input
    if not Path(input_path).is_file():
        sys.exit(f"[error] File not found: {input_path}")

    input_p     = Path(input_path)
    output_path = args.output or str(input_p.parent / (input_p.stem + "_tracked.mp4"))
    json_path   = args.json   or str(input_p.parent / (input_p.stem + "_crossings.json"))

    tracker = RaceTracker(
        video_path       = input_path,
        output_video     = output_path,
        output_json      = json_path,
        model_name       = args.model,
        conf_threshold   = args.conf,
        debounce_seconds = args.debounce,
        ocr_interval     = args.ocr_interval,
        known_racers     = args.racers,
    )
    tracker.process()


if __name__ == "__main__":
    main()
