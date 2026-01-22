import os
import shutil
import random

RAW_DIR = "PlantVillage"
OUT_DIR = "dataset"

SPLITS = {"train": 0.7, "val": 0.15, "test": 0.15}
random.seed(42)

# Remove old dataset
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)

# Create folder structure
for split in SPLITS:
    for cls in os.listdir(RAW_DIR):
        os.makedirs(os.path.join(OUT_DIR, split, cls), exist_ok=True)

for cls in os.listdir(RAW_DIR):
    images = os.listdir(os.path.join(RAW_DIR, cls))
    random.shuffle(images)

    total = len(images)
    train_end = int(SPLITS["train"] * total)
    val_end = train_end + int(SPLITS["val"] * total)

    split_map = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in split_map.items():
        for img in files:
            shutil.copy(
                os.path.join(RAW_DIR, cls, img),
                os.path.join(OUT_DIR, split, cls, img)
            )

print("✅ Dataset split successfully!")
