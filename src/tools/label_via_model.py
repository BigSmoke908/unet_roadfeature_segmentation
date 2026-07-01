from models import get_model_by_type
from const import RESOLUTION, CLASSES


'''
this script is supposed to be used for automatically labeling images to manually only correct the labeling instead of doing everything

TODO not implemented
'''


chkpnt = "checkpoints/unet_smp_checkpoint.pth.tar"
IMAGE_HEIGHT = RESOLUTION[0]
IMAGE_WIDTH = RESOLUTION[1]




