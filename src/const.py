import numpy as np
from datasets import CustomDataset


RESOLUTION = 160, 240  # images are reduced to this resolution before being fed into the model


# we need the classes used for training at multiple places -> this is used as a central point to define these classes
CLASSES = [
    CustomDataset.SIDE_LINE,
    CustomDataset.MIDDLE_LINE,
    CustomDataset.MIDDLE_LINE_DASHED,
    CustomDataset.CROSSWALK,
    CustomDataset.LEFT_ARROW,
    CustomDataset.RIGHT_ARROW,
    CustomDataset.STOP_LINE,
    CustomDataset.RESTRICTED_AREA,
    CustomDataset.PARKING_AREA,
    CustomDataset.MIXED_MIDDLE_LINE,
    CustomDataset.SPEED_LIMIT_30,
    CustomDataset.SPEED_LIMIT_50,
]
# CLASSES = [CityScapesDataset.CAR]

# is used whenever a collection of colors is needed somewhere
COLORS = np.array([
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (255, 128, 0), (128, 0, 255), (0, 128, 128), (128, 128, 0), (128, 128, 128), (128, 128, 0)
])


