from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import json


log_files = [
    "../logs/unet_smp_bceLossFunction.json",
    "../logs/unet_smp_DicescoreLossFunction.json",
    "../logs/unet_smp_FocalLossFunction.json",
    "../logs/unet_smp_FocalAndDiceLossFunction.json",
]


for file in log_files:
    full_training = json.loads(open(file, "+r").read())

    accuracy = [epoch["accuracy"] for epoch in full_training]
    dice_score = [epoch["dice_score"] for epoch in full_training]

    # plt.plot(accuracy, label=f"Accuracy, {file.split('/'[-1])}")
    plt.plot(dice_score, label=f"Dice-Score, {file.split('/')[-1].removesuffix(".json")}", linewidth=3)


ax = plt.gca()
    
# --- Major tick spacing (controls main grid spacing) ---
b = 1  # can be used to scale the full grid
ax.xaxis.set_major_locator(MultipleLocator(b * 5))   # change 20 → bigger = wider grid
ax.yaxis.set_major_locator(MultipleLocator(b * .15))  # change 0.2 as needed

# --- Minor tick spacing (controls "narrowness" of grid) ---
ax.xaxis.set_minor_locator(MultipleLocator(b * 1))    # smaller → denser grid
ax.yaxis.set_minor_locator(MultipleLocator(b * .03)) # smaller → denser grid

# ax.yaxis.set_major_formatter(FormatStrFormatter('%.1e'))

# --- Grid appearance ---
ax.grid(which='major', linestyle='-', alpha=0.7)  # main grid lines
ax.grid(which='minor', linestyle=':', alpha=0.5)   # finer grid lines

plt.legend()
plt.show()

