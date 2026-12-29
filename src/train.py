from pathlib import Path
import argparse
import json
import shutil

from ultralytics import YOLO
import torch

from .data import config


def metric_dict(result):
    b = result.box
    return {'precision': float(b.mp), 'recall': float(b.mr),
            'mAP50': float(b.map50), 'mAP50_95': float(b.map)}


def train(dataset, output, architecture='yolo11n', epochs=80, batch=None, device=None):
    if architecture not in ('yolo11n', 'yolo11s'):
        raise ValueError('Choose yolo11n or yolo11s.')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = config(dataset, output / 'split')
    batch = batch if batch is not None else (8 if architecture == 'yolo11n' else 4)
    device = device if device is not None else (0 if torch.cuda.is_available() else 'cpu')

    model = YOLO(f'{architecture}.pt')
    model.train(data=str(data), epochs=epochs, imgsz=960, batch=batch,
                device=device, workers=2, project=str(output), name='fit',
                seed=42, deterministic=True, patience=20, optimizer='AdamW',
                lr0=.001, freeze=0, pretrained=True, hsv_h=.01, hsv_s=.3,
                hsv_v=.3, degrees=12, translate=.08, scale=.35, fliplr=0,
                flipud=0, mosaic=.5, close_mosaic=10, plots=True)
    trained = Path(model.trainer.best)
    shutil.copy2(trained, output / 'best.pt')
    best = YOLO(str(output / 'best.pt'))
    val = best.val(data=str(data), split='val', imgsz=960, device=device,
                   plots=True, project=str(output), name='validation')
    summary = {'architecture': architecture, 'validation': metric_dict(val),
               'epochs_max': epochs, 'imgsz': 960, 'batch': batch, 'device': str(device)}
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', choices=['yolo11n', 'yolo11s'], default='yolo11n')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch', type=int)
    p.add_argument('--device')
    a = p.parse_args()
    print(json.dumps(train(a.dataset, a.output, a.model, a.epochs, a.batch, a.device), indent=2))
