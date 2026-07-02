import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
import cv2
from collections import defaultdict

from augmentations import base_transforms

from models import get_model_by_type
from const import RESOLUTION, CLASSES


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# create models
unet_smp_checkpoint = "checkpoints/unet_smp_checkpoint.pth.tar"
fast_scnn_checkpoint = "checkpoints/fast_scnn_checkpoint.pth.tar"

models = [
    (get_model_by_type("unet_smp", len(CLASSES), unet_smp_checkpoint), "UNET"),
    (get_model_by_type("fast_scnn", len(CLASSES), fast_scnn_checkpoint), "fast-SCNN"),
]

n = 100
timings = defaultdict(list)

for model in models:
    cap = cv2.VideoCapture("data/video/caudri2025_006.avi")
    i = 0
    ret = True
    while ret and i < n:
        i += 1
        ret, frame = cap.read()
        if not ret:
            break

        start = time.time()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = base_transforms(image=frame_rgb)["image"].unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred = torch.sigmoid(model[0](image))
            pred = (pred > 0.5).float()

        timings[model[1]].append(time.time() - start)


print(timings)




