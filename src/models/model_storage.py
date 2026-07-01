import torch
import torch.nn as nn

from .unet import UNET
from .unet_smp import UnetSMP
from .fast_scnn import FastSCNN


def get_model_by_type(model_type: str,
                      n_classes: int,
                      checkpoint: str=None,
                      device:str="cuda" if torch.cuda.is_available() else "cpu") -> nn.Module:
    """
    creates a model for the given model type

    this function should be used as the primary way for creating models

    Args:
        model_type (str): what architecture do you want to use ("unet", "unet_smp", "fast_scnn"), important notice: the "unet_scmp" model will have an encoder that is already trained on the image_net dataset
        n_classes (int): how many classes should the returned model detect
        checkpoint (str): optional, put the path to a checkpoint here, if you want to load weights that where trained before
        device (str): optional, can be used to specify if the model sits on the cpu/gpu, is automatically set to "cuda" if pytorch can find a cuda device
    """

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
    """
    is used to save the weights of a model to some filepath by the builtin pytorch methode

    Args:
        model: the model that you want to save
        path (str): filepath where the model will be saved
    """
    torch.save(model, path)


