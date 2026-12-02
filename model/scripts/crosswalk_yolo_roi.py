"""Detect crosswalk regions with the bundled YOLO weights."""

from functools import lru_cache
from pathlib import Path

from ultralytics import YOLO


WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'crosswalk.pt'


@lru_cache(maxsize=1)
def load_crosswalk_model():
    return YOLO(str(WEIGHTS))


def detect_crosswalk_rois(frame, *, device=''):
    """Return detected crosswalks as normalized [x, y, width, height] rectangles."""
    model = load_crosswalk_model()
    boxes = model.predict(
        frame,
        imgsz=model.overrides.get('imgsz', 416),
        conf=0.25,
        device=device or None,
        verbose=False,
    )[0].boxes
    if boxes is None or not len(boxes):
        return []

    coordinates = boxes.xyxyn.clamp(0, 1)
    sizes = coordinates[:, 2:] - coordinates[:, :2]
    valid = (sizes > 0).all(dim=1) & (sizes.prod(dim=1) > 1e-10)
    rectangles = coordinates[valid].tolist()
    regions = []
    for left, top, right, bottom in rectangles:
        # Keep the space between horizontally adjacent crossings clear.
        adjacent_on_right = any(
            right <= other_left and top < other_bottom and other_top < bottom
            for other_left, other_top, _, other_bottom in rectangles
        )
        if not adjacent_on_right:
            margin = min(0.25 * (right - left), 0.05)
            right = min(1.0, right + margin)
        regions.append([left, top, right - left, bottom - top])
    return regions
