
from pathlib import Path
import random
import shutil
import yaml

from ultralytics import YOLO

# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "dataset" / "data" / "images"
LABEL_DIR = ROOT / "dataset" / "data" / "labels-YOLO"

OUTPUT_DIR = ROOT / "dataset" / "road_damage"
MODEL_DIR = ROOT / "models"

# --------------------------------
# 2. CHECK DATASET
# --------------------------------

images = sorted(IMAGE_DIR.glob("*.jpg"))

if not images:
    raise FileNotFoundError(
        f"No JPG images found in {IMAGE_DIR}"
    )

print("Total images:", len(images))

# --------------------------------
# 3. SPLIT DATASET
# --------------------------------

random.seed(42)
random.shuffle(images)

total = len(images)

train_end = int(total * 0.70)
val_end = int(total * 0.90)

splits = {
    "train": images[:train_end],
    "val": images[train_end:val_end],
    "test": images[val_end:]
}

# Remove old split folders before preparing again
if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

for split in splits:
    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )
    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

    for image_path in splits[split]:

        label_path = LABEL_DIR / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label: {label_path}"
            )

        shutil.copy2(
            image_path,
            OUTPUT_DIR / "images" / split / image_path.name
        )

        shutil.copy2(
            label_path,
            OUTPUT_DIR / "labels" / split / label_path.name
        )

    print(split, "images:", len(splits[split]))

# --------------------------------
# 4. CREATE YOLO YAML FILE
# --------------------------------

data_config = {
    "path": str(OUTPUT_DIR.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {
        0: "pothole",
        1: "crack",
        2: "manhole"
    }
}

yaml_path = ROOT / "dataset" / "road_damage.yaml"

with open(yaml_path, "w") as file:
    yaml.safe_dump(data_config, file, sort_keys=False)

print("YOLO configuration created:", yaml_path)

# --------------------------------
# 5. TRAIN YOLO MODEL
# --------------------------------

print("Loading YOLO11n model...")

model = YOLO("yolo11n.pt")

print("Starting model training...")

model.train(
    data=str(yaml_path),
    epochs=5,
    imgsz=640,
    batch=4,
    patience=8,
    workers=0,
    project=str(ROOT / "runs"),
    name="CivicSight",
    exist_ok=True,
    seed=42
)

# --------------------------------
# 6. SAVE BEST MODEL
# --------------------------------

best_weights = (
    ROOT / "runs" / "CivicSight" / "weights" / "best.pt"
)

if not best_weights.exists():
    raise FileNotFoundError(
        f"Training weights not found: {best_weights}"
    )

MODEL_DIR.mkdir(exist_ok=True)

destination = MODEL_DIR / "best.pt"

shutil.copy2(best_weights, destination)

print("Training completed!")
print("Model saved at:", destination)