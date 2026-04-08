# 🕶️ Glasses Detection — Grounding DINO

Zero-shot detection of **sunglasses**, **eyeglasses**, and **glasses** on store display rack images using [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) via HuggingFace Transformers. No custom training required.

## How It Works

```
Input Image ➜ Grounding DINO (zero-shot) ➜ NMS filtering ➜ Annotated Image with bounding boxes
```

1. **Load** the input image (JPEG/PNG).
2. **Run inference** using [IDEA-Research/grounding-dino-base](https://huggingface.co/IDEA-Research/grounding-dino-base) with the text prompt `"sunglasses . eyeglasses . glasses ."`.
3. **Filter** overlapping detections via Non-Maximum Suppression (NMS).
4. **Draw** green bounding boxes on each detected pair.
5. **Save** the annotated result to the `output/` directory.

---

## Quick Start

### 1. Clone & set up a virtual environment

```bash
cd detect-glasses
python -m venv env
source env/bin/activate        # macOS / Linux
# env\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run detection

```bash
python detect_object.py --image your_photo.jpg
```

The annotated image is saved to **`output/your_photo.jpg`**.

---

## CLI Reference

| Flag | Short | Default | Description |
|---|---|---|---|
| `--image` | `-i` | *(required)* | Path to the input image |
| `--output-dir` | `-o` | `output` | Directory to save annotated images |
| `--threshold` | `-t` | `0.25` | Detection confidence threshold |
| `--iou` | | `0.3` | NMS IoU threshold — lower = fewer overlapping boxes |
| `--prompt` | | `sunglasses . eyeglasses . glasses .` | Text prompt for zero-shot detection |
| `--display` | | `false` | Open a GUI window to preview the result |

### Examples

**Basic usage** — detect and save:
```bash
python detect_object.py --image store_rack.jpg
# → output/store_rack.jpg
```

**Custom threshold** — stricter confidence filter:
```bash
python detect_object.py --image store_rack.jpg --threshold 0.4
```

**Custom output directory**:
```bash
python detect_object.py --image store_rack.jpg --output-dir results
# → results/store_rack.jpg
```

**Preview in GUI window**:
```bash
python detect_object.py --image store_rack.jpg --display
```

**Custom prompt** — detect a different object:
```bash
python detect_object.py --image store_rack.jpg --prompt "watch . wristwatch ."
```

---

## Detection Pipeline

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐     ┌──────────────┐
│  Input Image │────▶│  Grounding DINO  │────▶│     NMS     │────▶│  Draw Boxes  │
│  (PIL + CV2) │     │  (zero-shot det) │     │  (IoU=0.3)  │     │  (green, 3px)│
└─────────────┘     └──────────────────┘     └─────────────┘     └──────────────┘
                           │                        │                     │
                     text prompt:              removes               saves to
                     "sunglasses .             overlapping           output/
                      eyeglasses .             detections
                      glasses ."
```

### Key Components

| Function | Purpose |
|---|---|
| `load_model()` | Downloads and initializes the Grounding DINO model from HuggingFace |
| `detect()` | Runs zero-shot object detection with a text prompt |
| `clean_label()` | Normalizes raw labels into `sunglasses`, `eyeglasses`, or `glasses` |
| `nms()` | Non-Maximum Suppression to remove duplicate/overlapping detections |
| `merge_lens_pairs()` | *(disabled)* Merges side-by-side lens boxes into a single pair |
| `draw_boxes()` | Draws green bounding boxes on detected objects |

---

## Project Structure

```
detect-glasses/
├── detect_object.py      # Main detection script
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── env/                  # Python virtual environment
└── output/               # Auto-created — annotated images saved here
```

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | PyTorch — model inference backend |
| `transformers` | HuggingFace — Grounding DINO model & processor |
| `Pillow` | Image loading for the model |
| `opencv-python` | Image I/O, drawing bounding boxes |

---

## Output

Each detection is logged to the console:

```
  1. [sunglasses ]  score=0.48  box=(156,267)-(187,280)
  2. [eyeglasses ]  score=0.47  box=(156,240)-(186,250)
  ...
  Total: 37 glasses detected
  Saved to 'output/store_rack.jpg'
```

The annotated image contains green bounding boxes around every detected pair of glasses.

---

## Notes

- The model weights are downloaded automatically on first run (~800 MB) and cached locally by HuggingFace.
- Works best with clear, well-lit images of store display racks.
- Lower the `--threshold` to catch more detections (may include false positives), raise it for higher precision.
- Lower the `--iou` to aggressively remove overlapping boxes.
