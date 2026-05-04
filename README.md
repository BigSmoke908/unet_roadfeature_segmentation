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

