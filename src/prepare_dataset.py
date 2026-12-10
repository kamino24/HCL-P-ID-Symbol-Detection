import json
from pathlib import Path
from PIL import Image

ROOT = Path("dataset")
IMAGE_DIR = ROOT / "images"
LABEL_DIR = ROOT / "labels"

def convert_split(split_file, output_file):
    image_records = []
    annotations = []
    annotation_id = 1

    paths = (ROOT / split_file).read_text().splitlines()

    for image_id, relative_path in enumerate(paths, 1):
        image_path = ROOT / relative_path
        label_path = LABEL_DIR / (image_path.stem + ".txt")

        if not image_path.exists() or not label_path.exists():
            continue

        with Image.open(image_path) as im:
            width, height = im.size

        image_records.append({
            "id": image_id,
            "file_name": str(image_path),
            "width": width,
            "height": height
        })

        for line in label_path.read_text().splitlines():
            values = line.split()
            if len(values) != 5:
                continue

            cls, xc, yc, bw, bh = map(float, values)
            x = (xc - bw / 2) * width
            y = (yc - bh / 2) * height
            w = bw * width
            h = bh * height

            if w <= 0 or h <= 0:
                continue

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": int(cls),
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0
            })
            annotation_id += 1

    categories = json.loads((ROOT / "categories.json").read_text())

    result = {
        "images": image_records,
        "annotations": annotations,
        "categories": categories
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result))

    print(f"{output_file}: {len(image_records)} images, "
          f"{len(annotations)} annotations")

if __name__ == "__main__":
    convert_split("train.txt", ROOT / "annotations" / "instances_train.json")
    convert_split("val.txt", ROOT / "annotations" / "instances_val.json")
