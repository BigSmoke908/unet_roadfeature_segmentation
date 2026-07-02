import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

import cv2
import numpy as np
import torch

from models import get_model_by_type
from const import RESOLUTION, CLASSES, COLORS
from augmentations import base_transforms

"""
this script can be used to run the model on a given video with its output overlaid on the video to visualize how well the model performs
"""


chkpnt = "checkpoints/unet_smp_checkpoint.pth.tar"
rate = 30
IMAGE_HEIGHT = RESOLUTION[0]
IMAGE_WIDTH = RESOLUTION[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = get_model_by_type("unet_smp", len(CLASSES), checkpoint=chkpnt)
cap = cv2.VideoCapture("data/video/caudri2025_007.avi")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = base_transforms(image=frame_rgb)["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = torch.sigmoid(model(image))
        pred = (pred > 0.5).float()

    pred = pred.squeeze(0).cpu().numpy()  # (C, H, W)

    overlay = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
    for i, mask in enumerate(pred):
        color = COLORS[i % len(COLORS)]
        colored_mask = np.zeros_like(overlay)
        colored_mask[mask > 0] = color
        overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 1.0, 0)

    display = cv2.resize(overlay, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("Video", display)

    if cv2.waitKey(1) == 27:
        break

    # time.sleep(1/rate)

cap.release()
cv2.destroyAllWindows()

