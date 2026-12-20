import tempfile

import cv2
import streamlit as st

from model.predict import inference, load_models
from model.preprocess import read_image

st.title("Traffic Light Detection")

with st.spinner("Loading models..."):
    load_models()

conf = st.slider("Confidence", 0.05, 0.9, 0.25)
use_backup = st.checkbox("Use backup detector", value=True)
mode = st.radio("Input type", ["Image", "Video"])

if mode == "Image":
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        img = read_image(file.read())
        out, found = inference(img, 1280, conf, use_backup)
        st.image(out, channels="BGR")
        if found:
            st.table(found)
        else:
            st.info("No traffic lights found. Try lowering the confidence.")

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
            out, _ = inference(frame, size, conf, use_backup)
            placeholder.image(out, channels="BGR")
        cap.release()
        st.success("Done")
