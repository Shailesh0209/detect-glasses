"""
Detect sunglasses / eyeglasses on a store display rack and draw
bounding boxes around each detected pair.

Uses Grounding DINO (open-source, zero-shot object detector) via
HuggingFace Transformers — no custom training required.

Usage:
    python detect_objects.py --image sample.png
    python detect_objects.py --image sample.png --output result.jpg
    python detect_objects.py --image sample.png --threshold 0.2
"""

import argparse
import os
import sys
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


MODEL_ID = "IDEA-Research/grounding-dino-base"
PROMPT = "sunglasses . eyeglasses . glasses ."

BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)


def load_model(model_id: str):
    print(f"Loading model: {model_id}")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model.eval()
    return processor, model


def detect(
    pil_image: Image.Image,
    processor,
    model,
    text_prompt: str,
    box_threshold: float,
) -> list[dict]:
    inputs = processor(images=pil_image, text=text_prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=box_threshold,
        text_threshold=box_threshold,
        target_sizes=[pil_image.size[::-1]],
    )[0]

    detections = []
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        x1, y1, x2, y2 = box.cpu().numpy().astype(int)
        detections.append({
            "box": (int(x1), int(y1), int(x2), int(y2)),
            "score": float(score),
            "label": clean_label(label),
        })

    return detections


def clean_label(raw_label: str) -> str:
    """Pick the most specific label from the raw model output."""
    raw = raw_label.lower()
    if "sunglasses" in raw:
        return "sunglasses"
    if "eyeglasses" in raw:
        return "eyeglasses"
    return "glasses"


def nms(detections: list[dict], iou_thresh: float = 0.5) -> list[dict]:
    """Apply non-maximum suppression to remove overlapping boxes."""
    if not detections:
        return []

    boxes = np.array([d["box"] for d in detections], dtype=np.float32)
    scores = np.array([d["score"] for d in detections], dtype=np.float32)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        remaining = np.where(iou <= iou_thresh)[0]
        order = order[remaining + 1]

    return [detections[i] for i in keep]


def merge_lens_pairs(detections: list[dict], y_tol: int = 8, x_gap: int = 10) -> list[dict]:
    """
    Merge two side-by-side boxes that belong to the same pair of glasses.
    Two boxes are merged when they sit on the same horizontal line
    (vertical centres within y_tol), the horizontal gap between them
    is smaller than x_gap, and the resulting box wouldn't be wider than
    roughly 2x a single lens.
    """
    if not detections:
        return []

    def row_then_x(d):
        x1, y1, x2, y2 = d["box"]
        cy = (y1 + y2) / 2
        return (round(cy / y_tol), x1)

    dets = sorted(detections, key=row_then_x)
    merged = [dets[0].copy()]

    for det in dets[1:]:
        prev = merged[-1]
        px1, py1, px2, py2 = prev["box"]
        cx1, cy1, cx2, cy2 = det["box"]

        prev_cy = (py1 + py2) / 2
        cur_cy = (cy1 + cy2) / 2
        same_row = abs(prev_cy - cur_cy) < y_tol
        gap = cx1 - px2
        close = 0 <= gap < x_gap

        prev_w = px2 - px1
        cur_w = cx2 - cx1
        combined_w = max(px2, cx2) - min(px1, cx1)
        max_allowed = (prev_w + cur_w) * 1.5

        if same_row and close and combined_w <= max_allowed:
            merged[-1] = {
                "box": (min(px1, cx1), min(py1, cy1), max(px2, cx2), max(py2, cy2)),
                "score": max(prev["score"], det["score"]),
                "label": prev["label"],
            }
        else:
            merged.append(det.copy())

    return merged


def draw_boxes(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    result = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(result, (x1, y1), (x2, y2), BOX_COLOR, 3)
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect glasses on a store rack using Grounding DINO")
    p.add_argument("--image", "-i", required=True, help="Path to input image")
    p.add_argument("--output-dir", "-o", default="output",
                   help="Directory to save annotated images (default: output)")
    p.add_argument("--threshold", "-t", type=float, default=0.25,
                   help="Detection confidence threshold (default: 0.25)")
    p.add_argument("--iou", type=float, default=0.3,
                   help="NMS IoU threshold — lower = fewer overlapping boxes (default: 0.3)")
    p.add_argument("--prompt", default=PROMPT,
                   help=f'Text prompt for detection (default: "{PROMPT}")')
    p.add_argument("--display", action="store_true",
                   help="Open a GUI window to preview the result")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        print(f"ERROR: Could not read image '{args.image}'")
        sys.exit(1)

    h, w = image_bgr.shape[:2]
    print(f"Image: {w}x{h}")

    pil_image = Image.open(args.image).convert("RGB")

    processor, model = load_model(MODEL_ID)

    print(f"Detecting with prompt: \"{args.prompt}\"")
    print(f"Threshold: {args.threshold}\n")

    raw_detections = detect(pil_image, processor, model, args.prompt, args.threshold)
    print(f"Raw detections: {len(raw_detections)}")

    after_nms = nms(raw_detections, iou_thresh=args.iou)
    print(f"After NMS: {len(after_nms)}")

    # detections = merge_lens_pairs(after_nms)
    # print(f"After merging lens pairs: {len(detections)}\n")
    detections = after_nms

    for i, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det["box"]
        print(f"  {i:2d}. [{det['label']:11s}]  score={det['score']:.2f}  "
              f"box=({x1},{y1})-({x2},{y2})")

    result = draw_boxes(image_bgr, detections)

    print(f"\n  Total: {len(detections)} glasses detected")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, os.path.basename(args.image))
    cv2.imwrite(out_path, result)
    print(f"  Saved to '{out_path}'")

    if args.display:
        cv2.imshow("Glasses Detection", result)
        print("\n  Press any key to close ...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
