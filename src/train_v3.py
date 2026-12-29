from pathlib import Path
import argparse
import random
import shutil
from PIL import Image, ImageOps
from ultralytics import YOLO
from .data import config, manifest


def train_v3(dataset, output):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory")
    output.mkdir(parents=True)
    data_yaml = config(dataset, output / "split")
    images = output / "augmented/images"
    labels = output / "augmented/labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    rows = [r for r in manifest(dataset)
            if r["split"] == "train" and int(r["boxes"]) > 0]
    selected = random.Random(42).sample(rows, min(40, len(rows)))
    with (output / "split/train.txt").open("a") as f:
        for row in selected:
            original = dataset / "images" / row["image"]
            name = "invert_" + original.name
            with Image.open(original) as im:
                ImageOps.invert(im.convert("L")).convert("RGB").save(images / name)
            shutil.copy2(dataset / "labels" / original.with_suffix(".txt").name,
                         labels / Path(name).with_suffix(".txt"))
            f.write((images / name).as_posix() + "\n")
    model = YOLO("yolo11s.pt")
    model.train(data=str(data_yaml), epochs=80, imgsz=960, batch=4,
                device=0, workers=2, optimizer="AdamW", lr0=0.001,
                patience=20, pretrained=True, freeze=0, seed=42,
                deterministic=True, degrees=45, hsv_h=0.01, hsv_s=0.30,
                hsv_v=0.45, translate=0.08, scale=0.35, mosaic=0.5,
                close_mosaic=10, fliplr=0, flipud=0,
                project=str(output), name="fit", plots=True)
    best = output / "best.pt"
    shutil.copy2(model.trainer.best, best)
    return best, data_yaml


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(train_v3(args.dataset, args.output))
