"""对低照度、噪声和模糊图像做保持坐标不变的增强。"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image) -> tuple[Image.Image, list[str]]:
    """根据亮度、噪声和边缘强度选择增强，返回图像与实际操作记录。"""
    if min(image.size) < 3:
        return image, []

    rgb = np.asarray(image.convert("RGB"))
    scale = min(1.0, 640 / max(image.size))
    sample = rgb
    if scale < 1 and min(image.size) * scale >= 1:
        sample = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    median = cv2.medianBlur(gray, 3)
    nearly_flat = np.abs(cv2.Laplacian(median, cv2.CV_32F)) < 8
    residual = cv2.absdiff(gray, median)[nearly_flat]
    operations = []
    if residual.size and np.mean(residual >= 22) >= 0.025:
        rgb = cv2.medianBlur(rgb, 3)
        operations.append("median")
    elif residual.size and np.median(residual) >= 4:
        rgb = cv2.bilateralFilter(rgb, 5, 20, 3)
        operations.append("bilateral")

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[:, :, 0].copy()
    low, mid, high = np.percentile(gray, [10, 50, 90])
    backlit = low < 45 and high > 180
    if mid < 85 or (backlit and mid < 125):
        gamma = 0.65 if mid < 85 else 0.78
        lut = np.round(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
        lightness = cv2.LUT(lightness, lut)
        operations.append("gamma")
    if mid < 85 or backlit or high - low < 65:
        lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
        operations.append("clahe")

    sharpness = cv2.Laplacian(median, cv2.CV_32F).var()
    if sharpness < 60 and high - low >= 25:
        smooth = cv2.GaussianBlur(lightness, (0, 0), sigmaX=1.1)
        lightness = cv2.addWeighted(lightness, 1.45, smooth, -0.45, 0)
        operations.append("unsharp_mask")

    if any(op in operations for op in ("gamma", "clahe", "unsharp_mask")):
        lab[:, :, 0] = lightness
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return (Image.fromarray(rgb), operations) if operations else (image, operations)
