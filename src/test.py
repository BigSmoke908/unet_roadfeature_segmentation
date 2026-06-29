from utils import train_val_split
from utils import merge_city_scapes_dataset

# train_val_split(
#     "data/kaggle/images",
#     "data/kaggle/masks",)


def prepare_cityScapes_dataset():
    img_dir_root = "data/cityScapes/leftImg8bit/"
    label_dir_root = "data/cityScapes/gtFine/"
    sub_dirs = [
        f"train/{city}/"

        for city in [
            "aachen",
            "bochum",
            "bremen",
            "cologne",
            "darmstadt",
            "dusseldorf",
            "erfurt",
            "hamburg",
            "hanover",
            "jena",
            "krefeld",
            "monchengladbach",
            "strasbourg",
            "stuttgart",
            "tubingen",
            "ulm",
            "weimar",
            "zurich",
        ]
    ] + [
        f"val/{city}/"

        for city in [
            "frankfurt",
            "lindau",
            "munster",
        ]
    ]
    img_dest_dir = "data/cityScapes/merged/images/"
    label_dest_dir = "data/cityScapes/merged/masks/"


    merge_city_scapes_dataset(
        img_dir_root,
        label_dir_root,
        sub_dirs,
        img_dest_dir,
        label_dest_dir,
    )

    train_val_split(
        "data/cityScapes/merged/images/",
        "data/cityScapes/merged/masks/",
        img_suffix="leftImg8bit.png",
        mask_suffix="gtFine_labelIds.png",
    )


if __name__ == "__main__":
    # prepare_cityScapes_dataset()
    train_val_split(
        "data/custom/images/",
        "data/custom/masks/",
        # img_suffix="leftImg8bit.png",
        # mask_suffix="gtFine_labelIds.png",
        mask_suffix=".png",
    )



