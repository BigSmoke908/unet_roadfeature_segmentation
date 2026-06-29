import json
from labelme import utils
from PIL import Image
import numpy as np
from pathlib import Path



# TODO put real classes here/decide labels for that
CLASS_MAP = {
    # "_background_": 0,
    # "car": 255,
    "side_line" :  1,
    "middle_line":  2,
    "middle_line_dashed" :  3,
    "crosswalk": 4,
    "left_arrow": 5,
    "right_arrow": 6,
    "stop_line": 7,
    "restricted_area": 8,
    "parking_area": 9,
    "mixed_middle_line" : 10,
    "speed_limit_30": 11,
    "speed_limit_50": 12,
}


def process_json(json_path: Path):
    with open(json_path, "r") as f:
        data = json.load(f)

    # get image size
    image_height = data["imageHeight"]
    image_width = data["imageWidth"]

    # create label mask
    label_name_to_value = CLASS_MAP

    label_mask, _ = utils.shapes_to_label(
        img_shape=(image_height, image_width, 3),
        shapes=data["shapes"],
        label_name_to_value=label_name_to_value,
    )

    # save png next to json
    output_path = json_path.with_suffix(".png")

    Image.fromarray(label_mask.astype(np.uint8)).save(output_path)

    print(f"Saved: {output_path}")


def convert_labels(json_dir: str="data/custom/masks"):
    directory = Path(json_dir)

    json_files = list(directory.glob("*.json"))

    if not json_files:
        print("No JSON files found.")
        return

    for json_file in json_files:
        try:
            process_json(json_file)
        except Exception as ex:
            print(ex)



if __name__ == "__main__":
    convert_labels()
    
    # from matplotlib import pyplot as plt

    # for png_file in list(Path("data/custom/masks").glob("*png")):
    #     print(png_file)
    #     img = Image.open(png_file)
        
    #     plt.imshow(img)
    #     plt.show()
