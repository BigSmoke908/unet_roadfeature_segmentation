import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader

from models import get_model_by_type
from const import CLASSES
from datasets import CustomDataset
from augmentations import base_transforms


chkpnt = "checkpoints/unet_smp_checkpoint.pth.tar"
model_type = "unet_smp"
model = get_model_by_type(model_type, len(CLASSES), checkpoint=chkpnt)
device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = CustomDataset("data/val_images", "data/val_masks", base_transforms, CLASSES)
data_loader = DataLoader(
    dataset,
    batch_size=16,
    num_workers=8,
    pin_memory=True,
    shuffle=False,
)


num_correct = 0
num_pixels = 0
dice_score = 0
dice_per_class = torch.zeros(len(CLASSES), device=device)
model.eval()

with torch.no_grad():
    for x, y in data_loader:
        x = x.to(device)
        y = y.to(device)
        preds = torch.sigmoid(model(x))
        preds = (preds > 0.5).float()
        num_correct += (preds == y).sum()
        num_pixels += torch.numel(preds)
        dice_score += (2 * (preds * y).sum()) / (
            (preds + y).sum() + 1e-8
        )

        for c in range(len(CLASSES)):
            preds_c = preds[:, c]
            y_c = y[:, c]
            dice_per_class[c] += (2 * (preds_c * y_c).sum()) / (
                (preds_c + y_c).sum() + 1e-8
            )

dice_per_class /= len(data_loader)

class_names = {v: k for k, v in vars(CustomDataset).items() if isinstance(v, int)}
for class_id, score in zip(CLASSES, dice_per_class):
    print(f"{score.item():.4f} : {class_names.get(class_id, class_id)}")

