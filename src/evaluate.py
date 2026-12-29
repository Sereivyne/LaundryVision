from pathlib import Path
import argparse
import csv
import json
from ultralytics import YOLO
from .data import config
from .train import metric_dict


def evaluate(weights, dataset, output, split='test'):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = config(dataset, output / 'split')
    model = YOLO(str(weights))
    result = model.val(data=str(data), split=split, imgsz=960, plots=True,
                       project=str(output), name=split)
    summary = metric_dict(result)
    (output / f'{split}_metrics.json').write_text(json.dumps(summary, indent=2))
    with (output / f'{split}_per_class.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'name', 'AP50', 'AP50_95'])
        for row, cls in enumerate(result.box.ap_class_index):
            writer.writerow([int(cls), model.names[int(cls)], float(result.box.ap50[row]),
                             float(result.box.ap[row])])
    print('Plots:', result.save_dir)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    a = p.parse_args()
    print(evaluate(a.weights, a.dataset, a.output, a.split))
