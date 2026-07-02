import json
from tqdm import tqdm, trange

import torch
import torch.nn as nn
import torch.optim as optim

from segmentation_models_pytorch.losses import DiceLoss, FocalLoss

from models import get_model_by_type, save_model
from utils import (
    get_loaders,
    get_loaders_cityscapes,
    get_loaders_custom_dataset,
    check_accuracy,
    save_predictions_as_imgs,
)
from const import CLASSES
from augmentations import train_transform, base_transforms

# Hyperparameters etc.
MODEL_TYPE = "fast_scnn"  # "unet" or "fast_scnn" or "unet_smp"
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

WARMUP = 20  # no early stopping in the first n episodes
EARLY_STOP_WINDOW = 20  # if the dice score does not improve within this many episodes we stop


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

    # load weights if LOAD_MODEL is set, otherwise just create a new model with new weights
    if not LOAD_MODEL:
        model = get_model_by_type(MODEL_TYPE, len(CLASSES))
    else:
        model = get_model_by_type(MODEL_TYPE, len(CLASSES), checkpoint=CHECKPOINT_FILES[MODEL_TYPE])

    # dice = DiceLoss(mode='multilabel')
    # focal = FocalLoss(mode='multilabel')
    # loss_fn = lambda pred, target: dice(pred, target) + focal(pred, target)
    loss_fn = FocalLoss(mode="multilabel")
    # loss_fn = nn.BCEWithLogitsLoss()
    # loss_fn = DiceLoss(mode="multilabel")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # optimizer to change model weights

    # loader to handle loading and transforming images and labels for training and validation
    train_loader, val_loader = get_loaders_custom_dataset(
        TRAIN_IMG_DIR,
        TRAIN_MASK_DIR,
        VAL_IMG_DIR,
        VAL_MASK_DIR,
        BATCH_SIZE,
        train_transform,
        base_transforms,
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

    best_dice_score = 0
    epochs_without_improvement = 0
    best_checkpoint = None

    # run the full training
    try:
        for epoch in loop:
            train_fn(train_loader, model, optimizer, loss_fn, scaler, loop, postfix)

            # check accuracy)
            # print(f"Epoch: {epoch} ", end="")
            log.append(check_accuracy(val_loader, model, device=DEVICE, do_print=False))
            postfix["accuracy"] = log[-1]["accuracy"]
            postfix["dice_score"] = log[-1]["dice_score"]
            loop.set_postfix(**postfix)

            # early stopping logic -> stop 
            # if dice-score has not surpassed the previous record within some amount of epochs 
            # (only applies ince we leave the warmup period)
            if log[-1]["dice_score"] > best_dice_score:
                epochs_without_improvement = 0
                best_dice_score = log[-1]["dice_score"]

                # keep a copy of the best weights in RAM
                # (state_dict only returns references to the live tensors, so we have to clone)
                best_checkpoint = {
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                }
            else:
                epochs_without_improvement += 1

                if epochs_without_improvement >= EARLY_STOP_WINDOW and epoch > WARMUP:
                    break
    finally:
        # save log
        open("log.json", "+w").write(json.dumps(log, indent=2))

        if best_checkpoint is not None:
            save_model(best_checkpoint, path=CHECKPOINT_FILES[MODEL_TYPE])
            # restore the best weights so the example predictions come from the best model
            model.load_state_dict(best_checkpoint["state_dict"])

        # print some examples to a folder
        save_predictions_as_imgs(
            val_loader, model, folder="saved_images/", device=DEVICE
        )
