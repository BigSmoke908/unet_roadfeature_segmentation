from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import json


unet_vs_unet_smp = [
    ("../logs/full_runs/unet_24min.json", "Unet, 24min"),
    ("../logs/full_runs/unet_smp_11min.json", "Unet, pretrained encoder, 11min"),
]

loss_function_comparision = [
    ("../logs/full_runs/unet_smp_11min.json", "Unet, BCE-Lossfunction, 11min"),
    ("../logs/full_runs/unet_smp_4min_dicescoreLoss.json", "Unet, Dice-Score-Lossfunction, 4min"),
    ("../logs/full_runs/unet_smp_10min_focalLoss.json", "Unet, Focal-Lossfunction, 10min"),
    ("../logs/full_runs/unet_smp_5min_FocalAndDiceScoreLoss.json", "Unet, Dice-Score and Focallossfunction, 5min"),
]

unet_smp_vs_fast_scnn = [
    ("../logs/full_runs/unet_smp_10min_focalLoss.json", "Unet-SMP"),
    ("../logs/full_runs/fast_scnn.json", "Fast-SCNN")
]

# should be a list of tuples, where the first element is the log-path and the second element is a label for that log
LOGFILES = unet_smp_vs_fast_scnn

max_x, max_y = 0, 0

for file in LOGFILES:
    full_training = json.loads(open(file[0], "+r").read())

    # accuracy = [epoch["accuracy"] for epoch in full_training]
    dice_score = [epoch["dice_score"] for epoch in full_training]

    max_x = max(max_x, len(dice_score))
    max_y = max(max_y, max(dice_score) * 1.1)

    # plt.plot(accuracy, label=f"Accuracy, {file.split('/'[-1])}")
    plt.plot(dice_score, label=file[1], linewidth=1.5)


ax = plt.gca()
    
# --- Major tick spacing (controls main grid spacing) ---
b = 1  # can be used to scale the full grid
ax.xaxis.set_major_locator(MultipleLocator(b * 10))   # change 20 → bigger = wider grid
ax.yaxis.set_major_locator(MultipleLocator(b * .15))  # change 0.2 as needed

# --- Minor tick spacing (controls "narrowness" of grid) ---
ax.xaxis.set_minor_locator(MultipleLocator(b * 2))    # smaller → denser grid
ax.yaxis.set_minor_locator(MultipleLocator(b * .03)) # smaller → denser grid

# ax.yaxis.set_major_formatter(FormatStrFormatter('%.1e'))

# --- Grid appearance ---
ax.grid(which='major', linestyle='-', alpha=0.7)  # main grid lines
ax.grid(which='minor', linestyle=':', alpha=0.5)   # finer grid lines

plt.xlim(-.5, max_x)
plt.ylim(-.005, max_y)

plt.xlabel("Epochen")
plt.ylabel("Dice-Score über alle Klassen")

plt.legend()
plt.show()

