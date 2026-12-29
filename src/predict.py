from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO
import argparse
import json

CLASS_ID = [
    'Cuci dengan tangan', 'Jangan dicuci', 'Cuci dengan mesin',
    'Cuci mesin mode permanent press', 'Cuci mesin mode lembut',
    'Cuci pada suhu 30°C', 'Cuci pada suhu 40°C', 'Cuci pada suhu 50°C',
    'Cuci pada suhu 60°C', 'Cuci pada suhu 70°C', 'Cuci pada suhu 95°C',
    'Air dingin (1 titik, sekitar 30°C)', 'Air hangat (2 titik, sekitar 40°C)', 'Air panas (3 titik, sekitar 50°C)',
    'Gunakan pemutih jika diperlukan', 'Jangan gunakan pemutih',
    'Gunakan pemutih non-klorin', 'Setrika / uap', 'Jangan disetrika',
    'Setrika maksimal 110°C', 'Setrika maksimal 180°C', 'Setrika maksimal 200°C',
    'Jangan gunakan uap', 'Keringkan pakaian', 'Jangan diperas',
    'Jangan dikeringkan', 'Keringkan secara mendatar', 'Keringkan di tempat teduh'
]


def detect(model, image, confidence=.25):
    image = ImageOps.exif_transpose(image).convert('RGB')
    result = model.predict(image, imgsz=960, conf=confidence, iou=.40,
                           agnostic_nms=True, verbose=False)[0]
    detections = []
    for box in result.boxes:
        i = int(box.cls.item())
        detections.append({'class_id': i, 'label': CLASS_ID[i], 'confidence': float(box.conf.item()),
                           'xyxy': box.xyxy[0].tolist()})
    return Image.fromarray(result.plot()[:, :, ::-1]), detections


def predict(weights, source, output, confidence=.25):
    model = YOLO(str(weights))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = Path(source)
    images = sorted(p for p in source.glob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}) if source.is_dir() else [source]
    for p in images:
        with Image.open(p) as image:
            annotated, detections = detect(model, image, confidence)
        annotated.save(output / f'{p.stem}_pred.jpg')
        (output / f'{p.stem}.json').write_text(json.dumps(detections, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, default=Path('models/best_v3.pt'))
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', type=Path, default=Path('runs/predict'))
    p.add_argument('--confidence', type=float, default=.25)
    a = p.parse_args()
    predict(a.weights, a.source, a.output, a.confidence)
