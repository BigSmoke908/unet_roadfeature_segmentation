import torch
import torch.nn as nn

from .unet import UNET
from .unet_smp import UnetSMP
from .fast_scnn import FastSCNN


def get_model_by_type(model_type: str,
                      n_classes: int,
                      checkpoint: str=None,
                      device:str="cuda" if torch.cuda.is_available() else "cpu") -> nn.Module:
    if model_type == "unet":
        model = UNET(in_channels=3, out_channels=n_classes, features=[64, 128, 256, 512, 1024])
    elif model_type == "fast_scnn":
        model = FastSCNN(num_classes=n_classes)
    elif model_type == "unet_smp":
        model = UnetSMP(out_channels=n_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = model.to(device)
    
    # load weights from checkpoint if wanted
    if checkpoint is not None:
        checkpoint = torch.load(checkpoint, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["state_dict"])
    
    return model


def save_model(model, path: str):
    torch.save(model, path)


