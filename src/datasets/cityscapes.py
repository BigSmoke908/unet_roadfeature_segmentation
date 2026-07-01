import os
import numpy as np
from torch.utils.data import Dataset
import torch
import matplotlib.pyplot as plt
from PIL import Image


class CityScapesDataset(Dataset):
    ROAD = 7
    TERRAIN = 22
    CAR = 26
    BICYCLE = 33
    RIDER = 25
    VEGETATION = 21
    PERSON = 24

    def __init__ (self, image_dir, mask_dir, transform=None, relevant_classes=[CAR]):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)
        self.relevant_classes = relevant_classes
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index].replace("leftImg8bit.png", "gtFine_labelIds.png"))
        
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
        img, mask = self[index]

        plt.imshow(img)
        plt.imshow(mask, alpha=alpha)
        plt.show()
    
