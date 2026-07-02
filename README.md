# Semantic Segmentation von Straßenfeatures

>WICHTIG: in den Skripten werden relative Pfade verwendet. Daher müssen alle Python-Skript immer aus [`src/`](src/) aufgerufen werden!


## Training

### Modellarchitektur

Es stehen drei Modellarchitekturen zur Verfügung:

 - `UNET` [Implementierung](src/models/unet.py), Implementierung wurde von [hier](https://github.com/aladdinpersson/Machine-Learning-Collection/tree/master/ML/Pytorch/image_segmentation/semantic_segmentation_unet) übernommen
 - `UNET` mit vortrainiertem resnet34 Encoder [Implementierung](src/models/unet_smp.py)
 - `FastSCNN` [Implementierung](src/models/fast_scnn.py), Implementierung wurde von [hier](https://github.com/Tramac/Fast-SCNN-pytorch) übernommen

> Welche Architektur im Training verwendet wird, entscheidet die Konstante `MODEL_TYPE` in [train.py](src/train.py).

#### UNET mit resnet34-Encoder vs Fast-SCNN

Label aus dem Datensatz
![GroundTruth](img/pred.png)

Unet-Vorhersage
![Unet-Prediction](img/pred_unet_smp.png)

Fast-SCNN Vorhersage
![Fast-SCNN-Prediction](img/pred_fast_scnn.png)


### Early-Stopping

Die maximale Anzahl von Epochen wird in [train.py](src/train.py) über die Konstante `NUM_EPOCHS` gesteuert. Diese kann sehr hoch gewählt werden, da ein `Early-Stopping` implementiert ist, das Training bricht also automatisch ab, sobald die Modell-Genauigkeit auf dem `Validation-Set` stagniert. Anschließend wird das Modell mit der höchsten Genauigkeit auf dem `Validation-Set` in [checkpoints](src/checkpoints/) abgespeichert. Dieser Checkpoint kann später über die Methode `get_model_by_type` aus dem [Model-Paket](src/models/) wieder geladen werden, beispielsweise um inference zu betreiben.


### Modell-Performance bewerten

Während dem Training wird pro Epoche die Accuracy und der Dice-Score aufgezeichnet. Diese `JSON-Datei` kann anschließend über das Skript [show_log.py](src/tools/show_log.py) visualisiert werden. Dafür muss die Log-Datei in der Variable `LOGFILES` eingefügt werden. Die genaue Verwendung ist in dem Skript erläutert.

Neben dem Dice-Score während dem Training kann nachträglich auch der Dice-Score pro Klasse berechnet werden. Hierfür kann das [get_per_class_evaluation.py](src/tools/get_per_class_evaluation.py) Skript verwendet werden.


### Datenaugmentierung

Um die Generalisierung von dem Modell zu verbessern, sollte Datenaugmentation betrieben werden. Dafür wird hier die Bibliothek `albumentations` verwendet. Die Augementierungspipelines werden über die Variablen `train_transform` und `base_transforms` in [augmentations.py](src/augmentations.py) beschrieben.


### Konfiguation in `const.py`

Über die Konstante `CLASSES` in [const.py](src/const.py) kann gesteuert werden, welche Klassen durch das trainierte Modell erkannt werden sollen. Wichtig ist, dass diese Konstante bei Anwendung und dem Training von einem Modell identisch ist.

Ebenfalls kann in [const.py](src/const.py) die Auflösung mit denen die Bilder an das Modell weitergeben werden gesteuert werden. Auch diese Konstante muss zum Training und zur Inferenz gleich sein.


## Inferenz

Um ein trainiertes Modell auf einem Video auszuführen, kann das Skript [run_inferenz.py](src/tools/run_inference.py) verwendet werden. Dieses verwendet aktuell ein vortrainiertes Modell um die Straßenfeatures auf einem Video zu erkennen. Äquivalent dazu kann auch beispielsweise ein Kamera-Feed verarbeitet werden.


## Datasets

### Custom Dataset

Der eigene Datensatz wurde auf Basis von Onboard-Aufnahmen des Ostfalia-Cups erstellt. Die Bilder und Labels sind [hier](https://cloud.sonia.de/f/15650969) zu finden (Stand Projektabgabe, Anfang Juli 2026).


#### Bilder erzeugen

Zunächst müssen aus den aufgezeichnenten Video Bilder erzeugt werden. Das passiert über das Skript [preprocess_recorded_videos.py](src/tools/preprocess_recorded_videos.py). Die entsprechenden Pfade und die Framerate müssen in dem Skript konfiguriert werden.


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

Alternativ zum manuellen Labeln können Labels auch mit einem schon trainierten Modell erstellt werden. Diese sollten anschließend noch händisch in `labelme` validiert werden und können mit [diesem Skript](src/tools/label_via_model.py) erzeugt werden.

#### Mit gelabelten Daten trainieren

Nach dem Labeln müssen die `.json` Masken in `.png` Masken konvertiert werden. Dafür kann das Skript [labelme_json_to_png.py](src/tools/labelme_json_to_png.py) verwendet werden. Wenn das passiert ist muss der `train/validation`-Split erzeugt werden. Dafür wird das Skript [create_split.py](src/tools/create_split.py) verwendet.

### Carvana-Dataset

Das Carvana-Dataset sollte folgendermaßen gespeichert sein:
 - data/.../images/<objId>_<index>.jpg      -> Bild
 - data/.../masks/<objId>_<index>_mask.gif  -> Label zu dem Bild mit gleicher objId und Index


Die dazugehörige Python-Klasse befindet sich [hier](src/datasets/carvana.py).


### CityScapes-Dataset

Der City-Scapes Datensatz kann [hier](https://www.cityscapes-dataset.com/) gefunden werden.

#### Label-IDs

Das ist eine Auswahl der im City-Scapes Datensatz verwendeten Klassen:

 - road: 7
 - terrain: 22
 - car: 26
 - bicycle: 33
 - rider: 25
 - vegetation: 21
 - person: 24


## Python-Umgebung

Die Python-Umgebung ist mit [Astral-UV](https://docs.astral.sh/uv/) verwaltet. 

### Installation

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

### Neue Dependencies einfügen

Neue Dependencies sollten nicht direkt über pip installiert werden, sondern über `uv`, sodass diese für alle Entwickler verfügbar sind. Das geht beispielsweise so:

```bash
uv add numpy
```

