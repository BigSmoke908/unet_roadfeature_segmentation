import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from utils import train_val_split


train_val_split("data/custom/images", "data/custom/masks", mask_suffix=".png", seed=42,)


