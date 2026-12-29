from pathlib import Path
import argparse
import gradio as gr
from ultralytics import YOLO
from .predict import detect


def build_app(weights):
    model = YOLO(str(weights))

    def run(image, confidence):
        if image is None:
            return None, 'Silakan ambil atau unggah foto.'
        annotated, detections = detect(model, image, confidence)
        if not detections:
            return annotated, 'Tidak ada simbol terdeteksi. Coba dekatkan kamera dan perbaiki pencahayaan.'
        lines = [f'Jumlah simbol terdeteksi: {len(detections)}', '']
        for i, d in enumerate(detections, 1):
            lines += [f'{i}. {d["label"]}', f'    Confidence: {d["confidence"]:.2%}', '']
        return annotated, '\n'.join(lines)

    with gr.Blocks(title='LaundryVision AI') as demo:
        gr.Markdown('# LaundryVision AI\nDeteksi simbol perawatan pakaian menggunakan YOLO11s V3.\nAmbil foto label atau pilih gambar dari galeri.')
        with gr.Row():
            with gr.Column():
                image = gr.Image(sources=['upload', 'webcam'], type='pil', label='Foto Label Pakaian')
                confidence = gr.Slider(.05, .95, value=.25, step=.05, label='Confidence Threshold')
                button = gr.Button('Deteksi Simbol', variant='primary')
            with gr.Column():
                annotated = gr.Image(label='Hasil Object Detection')
                labels = gr.Textbox(label='Arti Simbol Perawatan', lines=12, interactive=False)
        gr.Markdown('Hasil merupakan prediksi model. Verifikasi simbol pada label asli.')
        button.click(run, [image, confidence], [annotated, labels])
    return demo


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, default=Path('models/best_v3.pt'))
    p.add_argument('--share', action='store_true')
    a = p.parse_args()
    build_app(a.weights).launch(share=a.share)
