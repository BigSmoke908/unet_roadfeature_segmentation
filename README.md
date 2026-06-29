# UV-Environment

Die Python-Umgebung ist aktuell mit [Astral-UV](https://docs.astral.sh/uv/) verwaltet. 

## Installation

Astral-UV kann [so](https://docs.astral.sh/uv/getting-started/installation/) installiert werden. Danach muss die Python-Umgebung aufgesetzt werden:

```bash
cd /pfad/zu/meinem/repo

# virtual Environment anlegen
uv venv --python 3.12

# virtuelles Environment aktivieren
source ./.venv/bin/activate

# dependencies installieren (muss immer ausgeführt werden, wenn sich diese ändern)
uv sync
```

## Neue Dependencies einfügen

Neue Dependencies sollte nicht direkt über pip installiert werden, sondern über `uv`, sodass diese für alle Nutzer verfügbar sind. Das geht beispielsweise so:

```bash
uv add numpy
```


## Datasets

### Caravan-Dataset

Das Caravan-Dataset sollte folgendermaßen gespeichert sein:
 - data/.../images/<objId>_<index>.jpg      -> Bild
 - data/.../masks/<objId>_<index>_mask.gif  -> Label zu dem Bild mit gleicher objId und Index


### CityScapes-Dataset

#### Label-IDs

This is a selection of the label IDs used in the CityScapes-Dataset

 - road: 7 (?)
 - terrain: 22
 - car: 26
 - bicycle: 33
 - rider: 25
 - vegetation: 21
 - person: 24


#### Einrichten

 - beide .zip-Files herunterladen und entpacken von [hier](https://cloud.sonia.de/apps/files/files/10767753?dir=/autonomesFahrenDatensaetze/cityScapes)
 - einen Order `src/data/cityScapes/` anlegen
 - beide entpackten Ordner darin platzieren
 - `test.py` ausführen, um die Verlinkungen für das Training zu erstellen + den Train/Validate Split zu erzeugen



### Custom Dataset

#### Labeln

Die Bilder sollten sich in [images](src/data/custom/images/) befinden, daneben die Masken in [masks](src/data/custom/masks/).

Das Labeln mit `labelme` kann über `uv tool run labelme` gestartet werden. Als Input und Outputordnern sollten die beiden oben genannten Ordner gewählt werden. Die Group-IDs für die Klassen sollten folgendermaßen gesetzt werden:

1. side_line
2. middle_line (durchgezogen)
3. middle_line_dashed
4. crosswalk
5. left_arrow
6. right_arrow
7. stop_line
8. restricted_area
9. parking_area
10. mixed_middle_line 
11. speed_limit_30
12. speed_limit_50

Nach dem Labeln müssen die `.json` Masken in `.png` Masken konvertiert werden. Dafür kann dieses [Python-Script](src/labelme_json_to_png.py) verwendet werden.


## Modellarchitektur

Es stehen zwei Modellarchitekturen zur Verfügung:

 - `UNET` ([src/model.py](src/model.py))
 - `FastSCNN` ([src/fast_scnn_model.py](src/fast_scnn_model.py)), portiert aus [Fast-SCNN-pytorch](https://github.com/Tramac/Fast-SCNN-pytorch) und auf einen einzelnen Tensor-Output (statt Tuple mit optionalem Aux-Output) vereinfacht, damit es zum bestehenden Trainings-/Eval-Code passt

Welches Modell trainiert/geladen wird, steuert die Konstante `MODEL_TYPE` in [src/train.py](src/train.py) (`"unet"` oder `"fast_scnn"`). Beide Modelle haben eigene Checkpoint-Dateien (siehe `CHECKPOINT_FILES` in [src/train.py](src/train.py)).

