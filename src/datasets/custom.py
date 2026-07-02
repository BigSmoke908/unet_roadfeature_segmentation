import os
import numpy as np
from torch.utils.data import Dataset
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image


class CustomDataset(Dataset):

    """
    implementation of pytorch Dataset class for the ostfaliacup dataset
    """

    SIDE_LINE = 1
    MIDDLE_LINE= 2
    MIDDLE_LINE_DASHED = 3
    CROSSWALK=4
    LEFT_ARROW=5
    # RIGHT_ARROW=6
    STOP_LINE=7
    RESTRICTED_AREA=8
    PARKING_AREA=9
    # MIXED_MIDDLE_LINE =10
    SPEED_LIMIT_30=11
    # SPEED_LIMIT_50=12

    def __init__ (self, image_dir, mask_dir, transform=None, relevant_classes=[MIDDLE_LINE_DASHED, STOP_LINE,]):
        """
        Args:
            image_dir (str): path to folder with all images
            mask_dir (str): path to folder with all mask files (PNGs)
            transform: optional, transforms used for augmentation
            relevant_classes (list[int]): only these classes will be loaded and returned by this object
        """

        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)
        self.relevant_classes = relevant_classes
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        """
        used to return an image + mask for the image with this index

        can be called like this: dataset[0]
        """

        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index].replace(".jpg", ".png"))
        
        image = np.array(Image.open(img_path).convert("RGB"))
        label_map = np.array(Image.open(mask_path), dtype=np.float32)

        masks = [(label_map == c).astype(np.float32) for c in self.relevant_classes]

        if self.transform is not None:
            augmentations = self.transform(image=image, masks=masks)
            image = augmentations["image"]
            masks = torch.stack(augmentations["masks"], dim=0)
        else:
            masks = torch.from_numpy(np.stack(masks, axis=0))

        return image, masks

    def show_image_with_mask(self, index, alpha=.3):
        """
        just for debugging purposes, shows an image to a given index with all labels overlaid on top
        """
        from const import COLORS  # has to be imported here to avoid circular import (this methode is only called when testing -> performance shouldnt be an issue anyways)

        img, masks = self[index]

        plt.imshow(img)
        handles = []
        for i, mask in enumerate(masks):
            color = COLORS[i % len(COLORS)]
            color_block = np.ones((*mask.shape, 3)) * np.array(color) / 255.0

            plt.imshow(color_block, alpha=mask * alpha)
            handles.append(mpatches.Patch(color=np.array(color) / 255.0))

        plt.legend(handles=handles, loc="upper right")
        plt.show()

