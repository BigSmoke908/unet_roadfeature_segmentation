import json
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm, trange
import torch.nn as nn
import torch.optim as optim
from models import UNET, FastSCNN, UnetSMP
from utils import (
    load_checkpoint,
    save_checkpoint,
    get_loaders,
    get_loaders_cityscapes,
    get_loaders_custom_dataset,
    check_accuracy,
    save_predictions_as_imgs,
)
from dataset import CustomDataset, CityScapesDataset

# Hyperparameters etc.
MODEL_TYPE = "unet_smp"  # "unet" or "fast_scnn" or "unet_smp"
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
NUM_EPOCHS = 200
NUM_WORKERS = 8
CLASSES = [
    CustomDataset.SIDE_LINE,
    # CustomDataset.MIDDLE_LINE,
    CustomDataset.MIDDLE_LINE_DASHED,
    # CustomDataset.CROSSWALK,
    # CustomDataset.LEFT_ARROW,
    # CustomDataset.RIGHT_ARROW,
    CustomDataset.STOP_LINE,
    # CustomDataset.RESTRICTED_AREA,
    # CustomDataset.PARKING_AREA,
    # CustomDataset.MIXED_MIDDLE_LINE,
    # CustomDataset.SPEED_LIMIT_30,
    # CustomDataset.SPEED_LIMIT_50,
]
# CLASSES = [CityScapesDataset.CAR]
IMAGE_HEIGHT = 160  # 1280 originally
IMAGE_WIDTH = 240  # 1918 originally
PIN_MEMORY = True
LOAD_MODEL = False
TRAIN_IMG_DIR = "data/train_images/"
TRAIN_MASK_DIR = "data/train_masks/"
VAL_IMG_DIR = "data/val_images/"
VAL_MASK_DIR = "data/val_masks/"
CHECKPOINT_FILES = {
    "unet": "checkpoints/unet_checkpoint.pth.tar",
    "fast_scnn": "checkpoints/fast_scnn_checkpoint.pth.tar",
    "unet_smp": "checkpoints/unet_smp_checkpoint.pth.tar",
}


def build_model(model_type):
    if model_type == "unet":
        return UNET(in_channels=3, out_channels=len(CLASSES), features=[64, 128, 256, 512, 1024])
    elif model_type == "fast_scnn":
        return FastSCNN(num_classes=len(CLASSES))
    elif model_type == "unet_smp":
        return UnetSMP(out_channels=len(CLASSES))
    raise ValueError(f"Unknown model type: {model_type}")


def train_fn(loader, model, optimizer, loss_fn, scaler, tqdm_visualizer=None, postfix=None):
    if tqdm_visualizer is None:
        loop = tqdm(loader)
    else:
        loop = loader

    if postfix is None:
        postfix = {}

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=DEVICE)
        targets = targets.float().to(device=DEVICE)

        # forward
        with torch.cuda.amp.autocast():
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        # backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # update tqdm loop
        postfix["loss"] = loss.item()
        if tqdm_visualizer is None:
            loop.set_postfix(**postfix)
        else:
            tqdm_visualizer.set_postfix(**postfix)


if __name__ == "__main__":

    train_transform = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Rotate(limit=35, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    val_transforms = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    model = build_model(MODEL_TYPE).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_loader, val_loader = get_loaders_custom_dataset(
        TRAIN_IMG_DIR,
        TRAIN_MASK_DIR,
        VAL_IMG_DIR,
        VAL_MASK_DIR,
        BATCH_SIZE,
        train_transform,
        val_transforms,
        NUM_WORKERS,
        PIN_MEMORY,
        rel_classes=CLASSES,
    )

    if LOAD_MODEL:
        load_checkpoint(torch.load(CHECKPOINT_FILES[MODEL_TYPE], map_location=torch.device('cpu')), model)


    log = []
    log.append(check_accuracy(val_loader, model, device=DEVICE))
    scaler = torch.cuda.amp.GradScaler()

    loop = trange(NUM_EPOCHS)
    postfix = {}

    for epoch in loop:
        train_fn(train_loader, model, optimizer, loss_fn, scaler, loop, postfix)

        # save model
        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer":optimizer.state_dict(),
        }

        # check accuracy)
        # print(f"Epoch: {epoch} ", end="")
        log.append(check_accuracy(val_loader, model, device=DEVICE, do_print=False))
        postfix["accuracy"] = log[-1]["accuracy"]
        postfix["dice_score"] = log[-1]["dice_score"]
        loop.set_postfix(**postfix)

    # save log
    open("log.json", "+w").write(json.dumps(log, indent=2))

    save_checkpoint(checkpoint, filename=CHECKPOINT_FILES[MODEL_TYPE])
    # print some examples to a folder
    save_predictions_as_imgs(
        val_loader, model, folder="saved_images/", device=DEVICE
    )
