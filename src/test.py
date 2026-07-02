import os
import shutil


def get_index(filename):
    return int(filename.split(".")[0])


images = os.listdir("data/custom/images")
masks = os.listdir("data/custom/masks")
unlabeled = []
for img in images:
    if img.replace("jpg", "json") not in masks:
        shutil.copy("data/custom/images/"+img, "data/custom/unlabeled_images/"+img)
        unlabeled.append(img)
print(len(unlabeled))

# images = os.listdir("data/custom/unlabeled_images")
# masks = os.listdir("data/custom/masks")
# unlabeled = list(images)
# unlabeled.sort(key=get_index)

# for img in range(0, len(unlabeled), 20):
#     print(unlabeled[img])
#     filename = unlabeled[img]
#     shutil.copyfile("data/custom/unlabeled_images/" + filename, "data/custom/images_to_label/" + filename)


# print(len(unlabeled))
