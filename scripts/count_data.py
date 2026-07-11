import os
d = r'D:\车牌识别系统\datasets\yolo_mixed_ccpd'
print('=== Mixed Dataset Stats ===')
for s in ['train','val','test']:
    img_dir = os.path.join(d,'images',s)
    n = len([f for f in os.listdir(img_dir) if f.endswith('.jpg')]) if os.path.exists(img_dir) else 0
    print(f'  {s}: {n} images')
for s in ['train','val']:
    lbl_dir = os.path.join(d,'labels',s)
    n = len([f for f in os.listdir(lbl_dir) if f.endswith('.txt')]) if os.path.exists(lbl_dir) else 0
    print(f'  {s}_labels: {n} labels')
t = sum(1 for f in os.listdir(os.path.join(d,'images','train')) if f.startswith('green_train_'))
v = sum(1 for f in os.listdir(os.path.join(d,'images','val')) if f.startswith('green_val_'))
te = sum(1 for f in os.listdir(os.path.join(d,'images','test')) if f.startswith('green_test_'))
print(f'  Green: train={t} val={v} test={te}')
print(f'  Total: {t+v+te} green plates')
