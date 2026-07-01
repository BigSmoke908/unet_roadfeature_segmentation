import numpy as np
from dataset import CustomDataset


RESOLUTION = 320, 480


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


# side, mid dashed, stop
