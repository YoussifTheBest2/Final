import cv2
import numpy as np


def read_image(file_bytes):
    return cv2.imdecode(np.frombuffer(file_bytes, np.uint8), 1)


def count_pixels(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 150)
    h = hsv[:, :, 0]
    return {
        "red": np.sum(bright & ((h < 10) | (h > 170))),
        "yellow": np.sum(bright & (h >= 12) & (h <= 35)),
        "green": np.sum(bright & (h >= 40) & (h <= 90)),
    }
