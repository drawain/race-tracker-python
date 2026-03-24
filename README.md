# Race Tracker

Processes a race video file, detects cars using YOLO26, reads their race numbers using Apple Vision OCR, and records the exact time each car's front crosses the vertical centre line of the frame.

## Directory layout

```
race-tracker-python/
├── race_tracker.py       # main script
├── pyproject.toml
├── poetry.lock
├── videos/               # place your input videos here (git-ignored)
│   ├── race1.mp4
│   ├── race1_tracked.mp4 # generated output
│   └── ...
└── README.md
```

## Outputs

| File | Description |
|---|---|
| `videos/<name>_tracked.mp4` | Annotated video with bounding boxes, race numbers, finish line, and crossing flashes |
| `videos/<name>_crossings.json` | Structured list of every crossing event with car number and timestamp |
| `videos/<name>_timing.csv` | Per-racer crossing times and lap deltas in CSV format |
| `videos/<name>_crossings/` | JPEG images of each car at the moment it crosses the finish line, masked to the car silhouette |

## Requirements

| Requirement | Notes |
|---|---|
| macOS (Apple Silicon recommended) | OCR uses the Apple Vision framework, which runs on the Neural Engine |
| Python 3.12 | Managed via Poetry |
| [Poetry](https://python-poetry.org) | Dependency and virtualenv management |
| [ffprobe](https://ffmpeg.org) | Optional — used to extract wall-clock timestamps from video metadata |

## Setup

**1. Install Poetry** (if not already installed)

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

**2. Clone the repository and install dependencies**

```bash
git clone <repo-url>
cd race-tracker-python
poetry install --no-root
```

Poetry will create an isolated virtualenv and install all dependencies automatically. On first run, YOLO26 model weights (~5 MB for the nano variant) are downloaded from Ultralytics automatically.

**3. Add your videos**

```bash
# The videos/ folder is git-ignored — place your input files there
cp /path/to/your/race.mp4 videos/
```

**4. (Optional) Install ffprobe for wall-clock timestamps**

```bash
brew install ffmpeg
```

Without ffprobe, timestamps in the output are relative to the video start (`HH:MM:SS.mmm`). With ffprobe, timestamps are the actual time of day the footage was recorded (ISO 8601).

## Running

```bash
poetry run python race_tracker.py <input_video> [options]
```

### Examples

Process a video with default settings:
```bash
poetry run python race_tracker.py videos/race.mp4
```

Specify known racer numbers — OCR readings are matched against this list for higher accuracy:
```bash
poetry run python race_tracker.py videos/race.mp4 --racers 979 42 7
```

Custom output paths and a larger, more accurate YOLO model:
```bash
poetry run python race_tracker.py videos/race.mp4 \
  -o videos/annotated.mp4 \
  -j videos/race_crossings.json \
  --model yolo26m
```

## All Options

| Option | Default | Description |
|---|---|---|
| `input` | — | Input video file path (required) |
| `-o`, `--output` | `<input>_tracked.mp4` | Output annotated video path |
| `-j`, `--json` | `<input_dir>/<name>_crossings.json` | Output JSON file path |
| `--racers NUMBER ...` | — | Known racer numbers on the track. When provided, OCR readings are matched against this list; the most frequently and confidently seen matching number wins. Crossing events are backfilled with the correct number after the full video is processed. |
| `--model` | `yolo26n-seg` | YOLO26 model variant. Segmentation models (`-seg` suffix) give a more precise front edge for crossing detection by using the car's pixel-level silhouette instead of its bounding box. Larger models are slower but more accurate: `yolo26n-seg` → `yolo26s-seg` → `yolo26m-seg`. Plain detection variants (`yolo26n`, `yolo26m`, etc.) are also supported and fall back to bbox-based front edge. |
| `--conf` | `0.35` | YOLO detection confidence threshold (0–1). Lower values detect more cars but increase false positives. |
| `--debounce` | `2.0` | Minimum seconds between crossings for the same car. Prevents repeated triggers while a car is stationary on the line. |
| `--ocr-interval` | `3` |
| `--processing-width PX` | — | Resize frames to this width before YOLO inference. Reduces the data sent to MPS, cutting GPU transfer time. Coordinates are scaled back to full resolution for drawing and OCR, so output quality is unaffected. Recommended: `1920` for 4K sources. |
| `--output-width PX` | — | Write the output video at this width (height is scaled to keep aspect ratio). All drawing happens on the downscaled frame, cutting VideoWriter encode time — the main bottleneck on 4K sources. OCR still runs on the full-resolution crop so number detection is unaffected. Recommended: `1920` for 4K sources. |

## Output format

### Annotated video

- **Green box** — detected car
- **Yellow box** — detected race number region on the car
- **Cyan vertical line** — finish / milestone line at the horizontal centre of the frame
- **Red flash** — car front crossing the line
- **Bottom-left** — frame timestamp

### `crossings.json`

```json
{
  "video_file": "videos/race1.mp4",
  "video_start_time": "2026-03-17T20:44:41+00:00",
  "fps": 120.0,
  "total_frames": 1236,
  "center_line_x": 1920,
  "crossings": [
    {
      "track_id": 1,
      "race_number": "979",
      "time": "2026-03-17T20:44:43.400000+00:00",
      "frame": 288,
      "center_x": 1920,
      "center_y": 1080
    }
  ]
}
```

`time` is wall-clock ISO 8601 if video metadata is present, otherwise relative `HH:MM:SS.mmm` from video start.

## How it works

1. **Detection & tracking** — YOLO26n (or the selected variant) runs on the MPS GPU to detect vehicles frame-by-frame. ByteTrack assigns a persistent ID to each car across frames.
2. **OCR** — Every `--ocr-interval` frames, Apple Vision (`VNRecognizeTextRequest`) reads text from the car's bounding box crop on the Neural Engine (~35 ms per call). All readings for each tracked car are accumulated with their confidence scores.
3. **Number resolution** — The best race number is the candidate with the highest total confidence score across all readings. When `--racers` is provided, only numbers from that list are considered; this dramatically reduces false positives from livery text.
4. **Crossing detection** — The car's front edge (leading `x` coordinate based on direction of travel) is compared against the centre line each frame. A crossing is logged when the front edge transitions across the line, subject to the debounce window.
5. **Backfill** — After all frames are processed, crossing events whose number was not yet resolved at the moment of crossing (car was new to the frame) are updated with the final resolved number.
