import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from models import get_model_by_type
from const import RESOLUTION, CLASSES
from augmentations import base_transforms
from labelme_json_to_png import CLASS_MAP


'''
this script is supposed to be used for automatically labeling images to manually only correct the labeling instead of doing everything

it runs the model on all images in a directory and writes the prediction as a labelme-compatible
polygon JSON next to it, so it can be opened and corrected in labelme like a normal annotation.
once corrected, labelme_json_to_png.py converts it into the PNG mask used during training.
'''


chkpnt = "checkpoints/unet_smp_checkpoint.pth.tar"
model_type = "unet_smp"
IMAGE_HEIGHT = RESOLUTION[0]
IMAGE_WIDTH = RESOLUTION[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# channel index (position in CLASSES) -> labelme label name, reusing the same names used by labelme_json_to_png.py
CLASS_NAMES = {v: k for k, v in CLASS_MAP.items()}

MIN_CONTOUR_AREA = 15        # contours smaller than this (in original image pixels) are dropped as noise
POLY_EPSILON_FACTOR = 0.005  # relative to the contour length, controls how aggressively polygons get simplified

model = get_model_by_type(model_type, len(CLASSES), checkpoint=chkpnt)
model.eval()


def mask_to_polygons(mask: np.ndarray) -> list:
    """
    turns a binary mask (H, W) into a list of simplified polygons via contour detection
    """

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        epsilon = POLY_EPSILON_FACTOR * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) < 3:
            continue

        polygons.append(approx.reshape(-1, 2).astype(float).tolist())

    return polygons


def label_image(image_path: Path, output_dir: Path):
    """
    runs the model on a single image and writes a labelme JSON with the predicted polygons next to it
    """

    image = np.array(Image.open(image_path).convert("RGB"))
    orig_height, orig_width = image.shape[:2]

    input_tensor = base_transforms(image=image)["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        preds = torch.sigmoid(model(input_tensor))
        preds = (preds > 0.5).float()

    preds = preds.squeeze(0).cpu().numpy()  # (C, H, W) at model resolution

    shapes = []
    for class_idx, class_id in enumerate(CLASSES):
        label = CLASS_NAMES.get(class_id)
        if label is None:
            continue

        mask = cv2.resize(preds[class_idx], (orig_width, orig_height), interpolation=cv2.INTER_NEAREST)

        for polygon in mask_to_polygons(mask):
            shapes.append({
                "label": label,
                "points": polygon,
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
            })

    # embed the image itself so labelme can open the file regardless of where output_dir is relative to image_path
    image_data = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    labelme_json = {
        "version": "5.4.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path.name,
        "imageData": image_data,
        "imageHeight": orig_height,
        "imageWidth": orig_width,
    }

    output_path = output_dir / image_path.with_suffix(".json").name
    with open(output_path, "w") as f:
        json.dump(labelme_json, f, indent=2)

    print(f"Saved: {output_path}")


def label_directory(image_dir: str = "data/custom/images", output_dir: str = "data/custom/masks"):
    """
    runs label_image on every image found in image_dir

    Args:
        image_dir (str): directory containing the raw, not yet labeled images
        output_dir (str): directory the labelme JSON files are written to
    """

    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = [p for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]

    if not image_paths:
        print("No images found.")
        return

    for image_path in image_paths:
        try:
            label_image(image_path, output_dir)
        except Exception as ex:
            print(ex)


if __name__ == "__main__":
    label_directory("data/custom/unlabeled_images", "data/custom/automatic_masks")
