# please run "streamlit run main.py" in order to run the code

import streamlit as st
import cv2
import tempfile
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

st.title("Traffic Light Detection")


@st.cache_resource
def load_models():
    main = YOLO(hf_hub_download(repo_id="dronefreak/lisa-yolo11x", filename="best.pt"))
    backup = YOLO("yolo11n.pt")
    return main, backup


main_model, backup_model = load_models()

conf = st.slider("Confidence", 0.05, 0.9, 0.25)
use_backup = st.checkbox("Use backup detector", value=True)
mode = st.radio("Input type", ["Image", "Video"])

COLORS = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "green": (0, 255, 0),
    "unknown": (255, 255, 255),
}


def count_pixels(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 150)
    h = hsv[:, :, 0]
    return {
        "red": np.sum(bright & ((h < 10) | (h > 170))),
        "yellow": np.sum(bright & (h >= 12) & (h <= 35)),
        "green": np.sum(bright & (h >= 40) & (h <= 90)),
    }


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def get_boxes(frame, size):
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


def draw(frame, size=1280):
    height, width = frame.shape[:2]

    for x1, y1, x2, y2, color, score in get_boxes(frame, size):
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

    return frame


if mode == "Image":
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), 1)
        st.image(draw(img), channels="BGR")

else:
    skip = st.slider("Process every Nth frame", 1, 10, 3)
    size = st.select_slider("Image size", [640, 960, 1280], value=640)
    file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if file:
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp.write(file.read())
        cap = cv2.VideoCapture(temp.name)
        placeholder = st.empty()
        count = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            if count % skip != 0:
                continue
            placeholder.image(draw(frame, size), channels="BGR")
        cap.release()
        st.success("Done")