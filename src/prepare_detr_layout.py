import json
import os
from pathlib import Path

root = Path("dataset")
coco = root / "coco"

for split, source_file, folder, annotation_file in [
    ("train", "train.txt", "train2017", "instances_train2017.json"),
    ("val", "val.txt", "val2017", "instances_val2017.json")
]:
    image_dir = coco / folder
    image_dir.mkdir(parents=True, exist_ok=True)

    paths = (root / source_file).read_text().splitlines()
    count = 0

    for item in paths:
        name = Path(item).name
        source = (root / "images" / name).resolve()
        destination = image_dir / name

        if not source.exists():
            raise FileNotFoundError(source)

        if not destination.exists():
            os.symlink(source, destination)

        count += 1

    original = json.loads(
        (root / "annotations" /
         ("instances_train.json" if split == "train"
          else "instances_val.json")).read_text()
    )

    for image in original["images"]:
        image["file_name"] = Path(image["file_name"]).name

    annotation_dir = coco / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)

    output = annotation_dir / annotation_file
    output.write_text(json.dumps(original))

    print(f"{split}: {count} images, "
          f"{len(original['annotations'])} annotations")
    print(f"Saved: {output}")

print("\nCOCO directory structure ready.")
