import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from model.preprocess import count_pixels

COLORS = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "green": (0, 255, 0),
    "unknown": (255, 255, 255),
}

_models = {}


def load_models():
    if not _models:
        _models["main"] = YOLO(hf_hub_download(repo_id="dronefreak/lisa-yolo11x", filename="best.pt"))
        _models["backup"] = YOLO("yolo11n.pt")
    return _models["main"], _models["backup"]


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def get_boxes(frame, size, conf, use_backup):
    main_model, backup_model = load_models()
    boxes = []

    res = main_model.predict(frame, conf=conf, imgsz=size, verbose=False)[0]
    for box, cls, score in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
        name = main_model.names[int(cls)].lower()
        if name.startswith("go"):
            color = "green"
        elif name.startswith("stop"):
            color = "red"
        else:
            color = "yellow"
        boxes.append([*map(int, box), color, float(score)])

    if use_backup:
        res = backup_model.predict(frame, conf=conf, imgsz=size, classes=[9], verbose=False)[0]
        for box, score in zip(res.boxes.xyxy, res.boxes.conf):
            b = list(map(int, box))
            if all(overlap(b, old[:4]) < 0.3 for old in boxes):
                boxes.append([*b, None, float(score)])

    return boxes


def inference(frame, size=1280, conf=0.25, use_backup=True):
    height, width = frame.shape[:2]
    results = []

    for x1, y1, x2, y2, color, score in get_boxes(frame, size, conf, use_backup):
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, width), min(y2, height)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        pixels = count_pixels(crop)
        best = max(pixels, key=pixels.get)

        if color is None:
            color = best if pixels[best] >= 5 else "unknown"
        elif color != "yellow" and best == "yellow" and pixels["yellow"] > 15:
            color = "yellow"

        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[color], 2)
        cv2.putText(frame, f"{color} {score:.2f}", (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[color], 2)
        results.append({"state": color, "confidence": round(score, 2)})

    return frame, results
