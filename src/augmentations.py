import albumentations as A
from albumentations.pytorch import ToTensorV2

from const import RESOLUTION


"""
in this script the transforms for train/val datasets are defined
"""


# scale images to the input size of the model + apply data augmentation and normalization
train_transform = A.Compose(
    [
        A.Resize(height=RESOLUTION[0], width=RESOLUTION[1]),
        A.Rotate(limit=10, p=0.3),                      # rotate images by up to 10 degrees to simulate a shaking camera while driving
        A.HorizontalFlip(p=0.5),                        # do a horizontal flip with 50% probability
        # A.VerticalFlip(p=0.1),                        # we dont need a vertical flip as we wont be driving upside down
        A.MotionBlur(blur_limit=21, p=0.2),
        A.GaussNoise(std_range=(0.01, 0.02), p=0.4),    # apply random noise over the image
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),    # change brightness and contrast a bit
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ],
)

# this transform only resizes and normalizes and is used for example for validation
base_transforms = A.Compose(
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
