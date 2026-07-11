import os, json
from pathlib import Path
from datetime import datetime
from PIL import Image

print("=" * 60)
print("  Fix: 为混合数据集生成YOLO标签文件(v2)")
print("=" * 60)

BASE = r"D:\车牌识别系统\datasets\yolo_mixed_ccpd"
IMAGES = os.path.join(BASE, "images")
LABELS = os.path.join(BASE, "labels")

def parse_ccpd_bbox(filename):
    name = Path(filename).stem
    parts = name.split('-')
    if len(parts) != 7:
        return None
    try:
        x1_y1, x2_y2 = parts[2].split('_')
        x1, y1 = x1_y1.split('&')
        x2, y2 = x2_y2.split('&')
        return int(x1), int(y1), int(x2), int(y2)
    except:
        return None

def bbox_to_yolo(x1, y1, x2, y2, img_w, img_h):
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w = abs(x2 - x1) / img_w
    h = abs(y2 - y1) / img_h
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"

total_done = 0
total_fail = 0

for split in ["train", "val"]:
    img_dir = os.path.join(IMAGES, split)
    lbl_dir = os.path.join(LABELS, split)
    os.makedirs(lbl_dir, exist_ok=True)
    
    jpg_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    print(f"\n[{split}] {len(jpg_files)} 张图片...")
    
    done = fail = 0
    for i, fname in enumerate(jpg_files):
        lbl_name = fname.rsplit('.', 1)[0] + '.txt'
        lbl_path = os.path.join(lbl_dir, lbl_name)
        
        if os.path.exists(lbl_path) and os.path.getsize(lbl_path) > 0:
            done += 1
            continue
        
        result = parse_ccpd_bbox(fname)
        if not result:
            fail += 1
            continue
        
        x1, y1, x2, y2 = result
        try:
            with Image.open(os.path.join(img_dir, fname)) as img:
                iw, ih = img.size
            with open(lbl_path, 'w') as f:
                f.write(bbox_to_yolo(x1, y1, x2, y2, iw, ih))
            done += 1
        except Exception as e:
            fail += 1
        
        if (i+1) % 50000 == 0:
            print(f"  ...{i+1}/{len(jpg_files)} ok={done} fail={fail}")
    
    total_done += done
    total_fail += fail
    print(f"  => ok={done}, fail={fail}")

with open(os.path.join(BASE, "label_progress.json"), 'w') as f:
    json.dump({"done": total_done, "fail": total_fail, "time": str(datetime.now())}, f)
print(f"\n总计: ok={total_done}, fail={total_fail}")
