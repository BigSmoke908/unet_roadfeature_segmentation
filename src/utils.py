import torch
import torchvision
from dataset import CarvanaDataset
from torch.utils.data import DataLoader

def save_checkpoint(state, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)

def load_checkpoint(checkpoint, model):
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])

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

def check_accuracy(loader, model, device="cuda"):
    num_correct = 0
    num_pixels = 0
    dice_score = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
            num_correct += (preds == y).sum()
            num_pixels += torch.numel(preds)
            dice_score += (2 * (preds * y).sum()) / (
                (preds + y).sum() + 1e-8
            )

    print(
        f"Got {num_correct}/{num_pixels} with acc {num_correct/num_pixels*100:.2f}"
    )
    print(f"Dice score: {dice_score/len(loader)}")
    model.train()

def save_predictions_as_imgs(
    loader, model, folder="saved_images/", device="cuda"
):
    model.eval()
    for idx, (x, y) in enumerate(loader):
        x = x.to(device=device)
        with torch.no_grad():
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
        torchvision.utils.save_image(
            preds, f"{folder}/pred_{idx}.png"
        )
        torchvision.utils.save_image(y.unsqueeze(1), f"{folder}{idx}.png")

    model.train()


import random
from pathlib import Path
from collections import defaultdict


def train_val_split(
    img_dir: str,
    mask_dir: str,
    train_img_dir: str,
    train_mask_dir: str,
    val_img_dir: str,
    val_mask_dir: str,
    split: float = 0.2,
) -> None:
    """
    does a train/validation split of the entire dataset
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
    for img_path in img_dir.glob("*.jpg"):
        mask_name = img_path.stem + "_mask.gif"
        mask_path = mask_dir / mask_name

        if mask_path.exists():
            pairs.append((img_path, mask_path))

    # Shuffle
    random.shuffle(pairs)

    # Split
    val_size = int(len(pairs) * split)
    val_pairs = pairs[:val_size]
    train_pairs = pairs[val_size:]

    copy_pairs(train_pairs, train_img_dir, train_mask_dir)
    copy_pairs(val_pairs, val_img_dir, val_mask_dir)


def train_val_split_by_object(
    img_dir: str,
    mask_dir: str,
    train_img_dir: str,
    train_mask_dir: str,
    val_img_dir: str,
    val_mask_dir: str,
    split: float = 0.2,
) -> None:
    """
    does a train/validation split, where the split is not done by splitting the number of images but the numbers objects
    -> use different cars for validation then for training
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

    # Group by object ID
    object_groups = defaultdict(list)

    for img_path in img_dir.glob("*.jpg"):
        stem = img_path.stem  # e.g. 0cdf5b5d0ce1_01
        object_id = stem.split("_")[0]

        mask_name = stem + "_mask.gif"
        mask_path = mask_dir / mask_name

        if mask_path.exists():
            object_groups[object_id].append((img_path, mask_path))

    # Shuffle object IDs
    object_ids = list(object_groups.keys())
    random.shuffle(object_ids)

    # Split objects
    val_size = int(len(object_ids) * split)
    val_ids = set(object_ids[:val_size])
    # train_ids = set(object_ids[val_size:])

    # Assign splits
    for obj_id, pairs in object_groups.items():
        if obj_id in val_ids:
            copy_pairs(pairs, val_img_dir, val_mask_dir)
        else:
            copy_pairs(pairs, train_img_dir, train_mask_dir)


# Copy files
def copy_pairs(pairs, img_out, mask_out):
    for img_path, mask_path in pairs:
        (img_out / img_path.name).symlink_to(img_path.resolve())
        (mask_out / mask_path.name).symlink_to(mask_path.resolve())

