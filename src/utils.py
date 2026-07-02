import numpy as np
import torch
import torchvision
from datasets import CarvanaDataset, CityScapesDataset, CustomDataset
from torch.utils.data import DataLoader
import random
from pathlib import Path
import os
import random
from pathlib import Path
from const import COLORS


def get_loaders(
    train_dir,
    train_maskdir,
    val_dir,
    val_maskdir,
    batch_size,
    train_transform,
    val_transform,
    num_workers=4,
    pin_memory=True,
):
    '''
    creates the loaders for the carvana dataset

    the loaders are later used during the training to interact with the train/val dataset
    '''

    train_ds = CarvanaDataset(
        image_dir=train_dir,
        mask_dir=train_maskdir,
        transform=train_transform,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )

    val_ds = CarvanaDataset(
        image_dir=val_dir,
        mask_dir=val_maskdir,
        transform=val_transform,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )

    return train_loader, val_loader


def get_loaders_cityscapes(
        train_dir,
        train_maskdir,
        val_dir,
        val_maskdir,
        batch_size,
        train_transform,
        val_transform,
        num_workers=12,
        pin_memory=True,
        rel_classes=[CityScapesDataset.CAR],
):
    '''
    creates the loaders for the cityscape dataset

    the loaders are later used during the training to interact with the train/val dataset

    Args:
        rel_classes (list[int]): classes that are used in training (only these are loaded from the dataset)
    '''

    train_ds = CityScapesDataset(
        train_dir,
        train_maskdir,
        relevant_classes=rel_classes,
        transform=train_transform,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )

    val_ds = CityScapesDataset(
        val_dir,
        val_maskdir,
        relevant_classes=rel_classes,
        transform=val_transform,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    return train_loader, val_loader


def get_loaders_custom_dataset(
        train_dir,
        train_maskdir,
        val_dir,
        val_maskdir,
        batch_size,
        train_transform,
        val_transform,
        num_workers=12,
        pin_memory=True,
        rel_classes=[CustomDataset.MIDDLE_LINE_DASHED],
):
    '''
    creates the loaders for the ostfaila-cup dataset

    the loaders are later used during the training to interact with the train/val dataset

    Args:
        rel_classes (list[int]): classes that are used in training (only these are loaded from the dataset)
    '''

    train_ds = CustomDataset(
        train_dir,
        train_maskdir,
        relevant_classes=rel_classes,
        transform=train_transform,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )

    val_ds = CustomDataset(
        val_dir,
        val_maskdir,
        relevant_classes=rel_classes,
        transform=val_transform,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )
    return train_loader, val_loader


def check_accuracy(loader, model, device="cuda", do_print=True):
    '''
    is called after every epoch to evaluate the model
    '''

    num_correct = 0
    num_pixels = 0
    dice_score = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
            num_correct += (preds == y).sum()
            num_pixels += torch.numel(preds)
            dice_score += (2 * (preds * y).sum()) / (
                (preds + y).sum() + 1e-8
            )

    if do_print:
        print(
            f"Got {num_correct}/{num_pixels} with acc {num_correct/num_pixels*100:.2f}"
        )
        print(f"Dice score: {dice_score/len(loader)}")
    model.train()
    return {"accuracy": float(num_correct/num_pixels*100), "dice_score": float(dice_score/len(loader)),}

def save_predictions_as_imgs(
    loader, model, folder="saved_images/", device="cuda"
):
    """
    saves some expected outputs along with actual outputs to give a better idea of how well the model is performing
    """

    model.eval()
    for idx, (x, y) in enumerate(loader):
        x = x.to(device=device)
        with torch.no_grad():
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()

            best_class = preds.argmax(dim=1)
            best_score = preds.max(dim=1).values

            colors = torch.tensor(
                COLORS,
                device=preds.device,
                dtype=torch.float32
            ) / 255.0

            preds_transformed = colors[best_class]      # (B,H,W,3)
            preds_transformed[best_score < 0.5] = 0
            preds_transformed = preds_transformed.permute(0, 3, 1, 2)  # (B,3,H,W)
            
            # now we need to do the same transformation with the labels
            best_actual_class = y.argmax(dim=1)
            best_actual_score = y.max(dim=1).values

            y_transformed = colors[best_actual_class]
            y_transformed[best_actual_score < 0.5] = 0
            y_transformed = y_transformed.permute(0, 3, 1, 2)
        torchvision.utils.save_image(
            preds_transformed, f"{folder}/pred_{idx}.png"
        )
        torchvision.utils.save_image(y_transformed, f"{folder}{idx}.png")

    model.train()


def train_val_split(
    img_dir: str,
    mask_dir: str,
    train_img_dir: str="data/train_images",
    train_mask_dir: str="data/train_masks",
    val_img_dir: str="data/val_images",
    val_mask_dir: str="data/val_masks",
    split: float=0.2,
    img_suffix: str=".jpg",
    mask_suffix: str="_mask.gif",
    seed: int=None,
    limit: int=None,
) -> None:
    """
    does a train/validation split of the entire dataset

    Args:
        img_dir (str): path of where the images come from
        mask_dir (str): path of where the masks come from
        train_img_dir (str): path of where the images for training go to
        train_mask_dir (str): path of where the masks for training go to
        val_img_dir (str): path of where the images for validation go to
        val_mask_dir (str): path of where the masks for validation go to
        split (float): how many of the images should be put into the validation set
        img_suffix (str): this is the suffix of image files
        mask_suffix (str): this is the suffix of mask files
        seed (int): can be provided as seed for the random shuffeling
        limit (int): can be provided to have at max this many images in total (test+validation set)
    """

    img_dir = Path(img_dir)
    mask_dir = Path(mask_dir)

    train_img_dir = Path(train_img_dir)
    train_mask_dir = Path(train_mask_dir)
    val_img_dir = Path(val_img_dir)
    val_mask_dir = Path(val_mask_dir)

    # Create output dirs
    for d in [train_img_dir, train_mask_dir, val_img_dir, val_mask_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Collect valid pairs
    pairs = []
    for img_path in img_dir.glob(f"*{img_suffix}"):
        # replace suffix to get corresponding mask name
        mask_name = img_path.name[:-len(img_suffix)] + mask_suffix
        mask_path = mask_dir / mask_name

        if mask_path.exists():
            pairs.append((img_path, mask_path))
    
    if seed is not None:
        random.seed(seed)
    # Shuffle
    random.shuffle(pairs)

    if limit is not None and len(pairs) > limit:
        pairs = pairs[:limit]

    # Split
    val_size = int(len(pairs) * split)
    val_pairs = pairs[:val_size]
    train_pairs = pairs[val_size:]

    copy_pairs(train_pairs, train_img_dir, train_mask_dir)
    copy_pairs(val_pairs, val_img_dir, val_mask_dir)


# Copy files
def copy_pairs(pairs, img_out, mask_out):
    for img_path, mask_path in pairs:
        (img_out / img_path.name).symlink_to(img_path.resolve())
        (mask_out / mask_path.name).symlink_to(mask_path.resolve())


def merge_city_scapes_dataset(img_dir_root: str, label_dir_root: str, sub_dirs: list[str], img_dest_dir: str, label_dest_dir: str) -> None:
    """
    merges the entire cityscapes-dataset into one single big dataset

    note, that no files are copied but links to the original files are created to prevent overbloating

    Args:
        img_dir_root (str): root of the img-dirs, should be for example "data/cityScapes/leftImg8bit/"
        label_dir_root (str): root of the label-dirs, should be for example "data/cityScapes/gtFine/"
        sub_dirs (list[str]): list of directories where images/labes are inside of the root-dirs, an entry is for example "train/aachen/"

        img_dest_dir (str): directory where the images should be, once the merge is finished
        label_dest_dir (str): directory where the labels should be, once the merge is finished
    """

    # make sure the destination directories exist
    Path(img_dest_dir).mkdir(parents=True, exist_ok=True)
    Path(label_dest_dir).mkdir(parents=True, exist_ok=True)

    # go through all sub-directories
    for sub_dir in sub_dirs:
        
        for img_file in os.listdir(img_dir_root + sub_dir):
            label_file = img_file.replace("leftImg8bit.png", "gtFine_labelIds.png")
            # print(img_file, "  ", label_file)

            # only use this image if the label also exists
            if os.path.exists(label_dir_root + sub_dir + label_file):
                img_file_path = Path(img_dir_root + sub_dir + img_file)
                label_file_path = Path(label_dir_root + sub_dir + label_file)

                (Path(img_dest_dir) / img_file).symlink_to(img_file_path.resolve())
                (Path(label_dest_dir) / label_file).symlink_to(label_file_path.resolve())
            else:
                print(f"[ERROR] could not find labels for {sub_dir}{img_file}")

