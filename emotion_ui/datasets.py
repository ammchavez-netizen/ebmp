"""Loaders for the evaluation datasets. Images are read from local folders only.

None of these datasets may be committed to the repository (JAFFE forbids redistribution, KDEF and
FER are for non-commercial research); keep them under data/, which is in .gitignore.
"""
import os

import cv2
import numpy as np

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
JAFFE_CODES = {"AN": "angry", "DI": "disgust", "FE": "fear", "HA": "happy", "NE": "neutral",
               "SA": "sad", "SU": "surprise"}
KDEF_CODES = {"AF": "fear", "AN": "angry", "DI": "disgust", "HA": "happy", "NE": "neutral",
              "SA": "sad", "SU": "surprise"}
KDEF_ANGLES = {"FL": "full left", "HL": "half left", "S": "straight", "HR": "half right",
               "FR": "full right"}
ANGLE_ORDER = ["full left", "half left", "straight", "half right", "full right"]


def _images(folder):
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXT):
                yield os.path.join(root, f)


def read_grey(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("unreadable image: %s" % path)
    return img


def read_bgr(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("unreadable image: %s" % path)
    return img


def class_folders(root, labels):
    """Kaggle layout: root/<label>/<image>. Returns [(path, label)] for the known labels."""
    found = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    unknown = [d for d in found if d not in labels]
    if unknown:
        raise ValueError("folders that are not model labels: %s" % unknown)
    items = []
    for label in found:
        items.extend((p, label) for p in _images(os.path.join(root, label)))
    return items


def parse_jaffe(filename):
    """KA.AN1.39.tiff -> angry. Returns None for files that do not follow the naming scheme."""
    parts = os.path.basename(filename).split(".")
    if len(parts) < 3:
        return None
    return JAFFE_CODES.get(parts[1][:2].upper())


def jaffe(root):
    return [(p, parse_jaffe(p)) for p in _images(root) if parse_jaffe(p)]


def parse_kdef(filename):
    """AF01ANS.JPG -> ("fear", "straight"); BM23HAHR.JPG -> ("happy", "half right")."""
    stem = os.path.splitext(os.path.basename(filename))[0].upper()
    if len(stem) < 7 or stem[0] not in "AB" or stem[1] not in "FM":
        return None
    emotion, angle = KDEF_CODES.get(stem[4:6]), KDEF_ANGLES.get(stem[6:])
    if emotion is None or angle is None:
        return None
    return emotion, angle


def kdef(root):
    items = []
    for p in _images(root):
        parsed = parse_kdef(p)
        if parsed:
            items.append((p, parsed[0], parsed[1]))
    return items


def photos(root, labels):
    """Your own labelled photos: root/<condition>/<label>/<image>, e.g. photos/glasses/happy/1.jpg."""
    items = []
    for cond in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        for p, label in class_folders(os.path.join(root, cond), labels):
            items.append((p, label, cond))
    return items


def gamma(img, g):
    """Simulated lighting: g < 1 brightens, g > 1 darkens (applied before face detection)."""
    if g == 1:
        return img
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255.0 + 0.5, 0, 255).astype("uint8")
    return cv2.LUT(img, lut)
