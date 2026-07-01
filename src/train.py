import json
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm, trange
import torch.nn as nn
import torch.optim as optim
from models import get_model_by_type, save_model
from utils import (
    get_loaders,
    get_loaders_cityscapes,
    get_loaders_custom_dataset,
    check_accuracy,
    save_predictions_as_imgs,
)
from datasets import CustomDataset, CityScapesDataset
from const import RESOLUTION, CLASSES

# Hyperparameters etc.
MODEL_TYPE = "unet"  # "unet" or "fast_scnn" or "unet_smp"
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
NUM_EPOCHS = 500
NUM_WORKERS = 12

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


def train_fn(loader, model, optimizer, loss_fn, scaler, tqdm_visualizer=None, postfix=None):
    '''
    training function, is called every epoch
    '''

    # we want a seperate progress bar for every epoch, only if no global progressbar for the full training exists
    if tqdm_visualizer is None:
        loop = tqdm(loader)
    else:
        loop = loader

    if postfix is None:
        postfix = {}

    # go through the full training dataset and update the model every time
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

    # scale images to the input size of the model + apply data augmentation and normalization
    train_transform = A.Compose(
        [
            A.Resize(height=RESOLUTION[0], width=RESOLUTION[1]),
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

    # the validation images should only be resized and normalized
    val_transforms = A.Compose(
        [
            A.Resize(height=RESOLUTION[0], width=RESOLUTION[1]),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    # load weight if LOAD_MODEL is set, otherwise just create a new model with new weights
    if not LOAD_MODEL:
        model = get_model_by_type(MODEL_TYPE, len(CLASSES))
    else:
        model = get_model_by_type(MODEL_TYPE, len(CLASSES), checkpoint=CHECKPOINT_FILES[MODEL_TYPE])

    loss_fn = nn.BCEWithLogitsLoss()  # loss function to calculate current error  TODO test other functions
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # optimizer to change model weights

    # loader to handle loading and transforming images and labels for training and validation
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


    # log that will later be saved with information about all epochs
    log = []
    log.append(check_accuracy(val_loader, model, device=DEVICE))
    scaler = torch.cuda.amp.GradScaler()

    # needed for logging while training
    loop = trange(NUM_EPOCHS)
    postfix = {}

    # run the full training
    try:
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
    finally:
        # save log
        open("log.json", "+w").write(json.dumps(log, indent=2))

        save_model(checkpoint, path=CHECKPOINT_FILES[MODEL_TYPE])
        # print some examples to a folder
        save_predictions_as_imgs(
            val_loader, model, folder="saved_images/", device=DEVICE
        )
