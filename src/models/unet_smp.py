import torch.nn as nn
import segmentation_models_pytorch as smp


class UnetSMP(nn.Module):
    """
    basically just a wrapper around the UNET Class of segmentation_models_pytorch

    -> has pretrained encoder weights
    """

    def __init__(self, in_channels=3, out_channels=1, ):
        super(UnetSMP, self).__init__()

        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=out_channels,
            decoder_channels=[1024, 512, 256, 128, 64],
        )

    def forward(self, x):
        return self.model.forward(x)

