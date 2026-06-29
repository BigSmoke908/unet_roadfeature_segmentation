import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import torch
from matplotlib import pyplot as plt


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



    print(len(ds))
    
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
    ds = CityScapesDataset(
        "data/cityScapes/leftImg8bit/train/aachen/",
        "data/cityScapes/gtFine/train/aachen/",
    )

    print(len(ds))

    # img_dir = "data/cityScapes/leftImg8bit/train/aachen/"
    # mask_dir = "data/cityScapes/gtFine/train/aachen/"

    # mask_file = "aachen_000000_000019_gtFine_color.png"
    # mask_ids_file = "aachen_000000_000019_gtFine_instanceIds.png"
    # maks_label_ids_file = "aachen_000000_000019_gtFine_labelIds.png"
    # mask_polygons_file = "aachen_000000_000019_gtFine_polygons.json"

    # img_file = "aachen_000000_000019_leftImg8bit.png"

    # polygons_file_content = json.load(open(mask_dir + mask_polygons_file))
    # object_types = set(o["label"] for o in polygons_file_content["objects"])
    
    # for label in object_types:
    #     img = Image.open(img_dir + img_file)
    #     mask = Image.open(mask_dir + maks_label_ids_file)
    #     print(np.array(mask))
    #     # plt.imshow(img)
    #     plt.imshow(mask)
    #     # plt.imshow(mask, alpha=.3)

    #     for obj in polygons_file_content["objects"]:
    #         if obj["label"] == label:
    #             plt.scatter([x[0] for x in obj["polygon"]], [y[1] for y in obj["polygon"]], s=5, label=obj["label"])
    #     print(label)
    #     # plt.legend()
    #     # plt.tight_layout()
    #     plt.show()

