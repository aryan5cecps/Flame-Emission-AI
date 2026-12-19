from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from io import BytesIO

register_heif_opener()

PROJECT = Path(__file__).resolve().parent
MAX_IMAGE_SIZE = 900


def analyse(image, filename):
    height, width = image.shape[:2]

    scale = min(
        1.0,
        MAX_IMAGE_SIZE / max(height, width)
    )

    if scale < 1:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    height, width = image.shape[:2]


    # Multi-region ROI: keep nearby flame candidates, not just the largest.
    hsv_full = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    H_full, S_full, V_full = cv2.split(hsv_full)
    warm = (H_full <= 38) | (H_full >= 175)
    strong = warm & (S_full >= 150) & (V_full >= 210)
    relaxed = warm & (S_full >= 135) & (V_full >= 145)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(relaxed.astype(np.uint8)*255, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(50, int(height*width*0.00015))
    components = []
    for k in range(1, n):
        x0, y0, ww, hh, area = map(int, stats[k])
        if area < min_area:
            continue
        seed_count = int(np.count_nonzero(strong & (labels == k)))
        components.append((k, x0, y0, x0+ww, y0+hh, area, seed_count))
    anchors = [c for c in components if c[6] >= max(12, int(c[5]*0.015))]
    if not anchors:
        raise ValueError('No significant bright flame detected.')
    anchor = max(anchors, key=lambda c: c[6])
    kept = [anchor]
    # Allow nearby disconnected flames, but limit distant warm reflections.
    gap_x, gap_y = int(width*0.23), int(height*0.22)
    for c in components:
        if c[0] == anchor[0] or c[5] < max(min_area, anchor[5]*0.015):
            continue
        dx = max(0, anchor[1]-c[3], c[1]-anchor[3])
        dy = max(0, anchor[2]-c[4], c[2]-anchor[4])
        if dx <= gap_x and dy <= gap_y:
            kept.append(c)
    x1 = max(0, min(c[1] for c in kept)-20)
    y1 = max(0, min(c[2] for c in kept)-int(height*0.08))
    x2 = min(width, max(c[3] for c in kept)+20)
    y2 = min(height, max(c[4] for c in kept)+20)
    x, y, w, h = x1, y1, x2-x1, y2-y1
    if w <= 10 or h <= 10:
        raise ValueError('Flame region too small.')
    region = image[y:y+h, x:x+w].copy()
    # Restrict segmentation to neighborhoods of the retained components.
    support = np.isin(labels, [c[0] for c in kept]).astype(np.uint8)*255
    support = cv2.dilate(support, np.ones((15, 15), np.uint8))
    support_roi = support[y:y+h, x:x+w] > 0
    hsv = cv2.cvtColor(
        region, cv2.COLOR_BGR2HSV
    )

    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    # Start with probable foreground.
    # GrabCut will refine these labels.
    grabcut_mask = np.full(
        (h, w),
        cv2.GC_PR_FGD,
        dtype=np.uint8
    )
