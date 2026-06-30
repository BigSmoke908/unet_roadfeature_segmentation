import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import torch
from matplotlib import pyplot as plt
import matplotlib.patches as mpatches


class CarvanaDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index].replace(".jpg", "_mask.gif"))
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        mask[mask == 255.0] = 1.0

        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        return image, mask

class CustomDataset(Dataset):

    SIDE_LINE = 1
    MIDDLE_LINE= 2
    MIDDLE_LINE_DASHED = 3
    CROSSWALK=4
    LEFT_ARROW=5
    RIGHT_ARROW=6
    STOP_LINE=7
    RESTRICTED_AREA=8
    PARKING_AREA=9
    MIXED_MIDDLE_LINE =10
    SPEED_LIMIT_30=11
    SPEED_LIMIT_50=12

    def __init__ (self, image_dir, mask_dir, transform=None, relevant_classes=[MIDDLE_LINE_DASHED, STOP_LINE,]):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)
        self.relevant_classes = relevant_classes
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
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
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
            (0, 255, 255), (255, 128, 0), (128, 0, 255), (0, 128, 128), (128, 128, 0),
        ]

        img, masks = self[index]

        plt.imshow(img)
        handles = []
        for i, mask in enumerate(masks):
            color = colors[i % len(colors)]
            color_block = np.ones((*mask.shape, 3)) * np.array(color) / 255.0

            plt.imshow(color_block, alpha=mask * alpha)

            class_id = self.relevant_classes[i]
            label = next(
                (name for name, value in vars(type(self)).items() if value == class_id and name.isupper()),
                str(class_id),
            )
            handles.append(mpatches.Patch(color=np.array(color) / 255.0, label=label))

        plt.legend(handles=handles, loc="upper right")
        plt.show()

    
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


if __name__ == "__main__":
    from matplotlib import pyplot as plt
    import numpy as np
    import json
    ds = CustomDataset(
        "data/train_images",
        "data/train_masks",
        relevant_classes=[CustomDataset.CROSSWALK, CustomDataset.MIDDLE_LINE_DASHED, CustomDataset.STOP_LINE, CustomDataset.SIDE_LINE]
    )

    print(len(ds))
    for i in range(len(ds)):
        ds.show_image_with_mask(i)

