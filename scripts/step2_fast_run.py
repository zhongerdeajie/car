from ultralytics import YOLO
import os

SUBSET_DIR = r'D:\车牌识别系统\datasets\yolo_mixed_ccpd_subset'
subset_yaml = os.path.join(SUBSET_DIR, 'dataset.yaml')

with open(subset_yaml, 'w', encoding='utf-8') as f:
    f.write('path: ' + SUBSET_DIR + '\n')
    f.write('train: ' + os.path.join(SUBSET_DIR, 'images', 'train') + '\n')
    f.write('val: ' + os.path.join(SUBSET_DIR, 'images', 'val') + '\n')
    f.write('nc: 1\nnames: ["license_plate"]\n')

print('dataset.yaml fixed')
print('Starting YOLO fast training...')

model = YOLO(r'D:\车牌识别系统\models\ccpd2019_detector\weights\best.pt')
results = model.train(
    data=subset_yaml,
    epochs=10, imgsz=160, batch=64, device='cpu',
    project=r'D:\车牌识别系统\models\yolo_mixed_detector_fast',
    name='train', exist_ok=True, verbose=True,
    patience=3, workers=16, cache=True,
    augment=False, mosaic=0.5, mixup=0.0, copy_paste=0.0,
)
print('Done!')
