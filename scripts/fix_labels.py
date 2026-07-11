import os
import json
from pathlib import Path
from datetime import datetime
from PIL import Image
import re

print("=" * 60)
print("  Fix: 为混合数据集生成YOLO标签文件")
print("=" * 60)

BASE = r"D:\车牌识别系统\datasets\yolo_mixed_ccpd"
IMAGES = os.path.join(BASE, "images")
LABELS = os.path.join(BASE, "labels")

PROGRESS = os.path.join(BASE, "label_progress.json")

def parse_ccpd_bbox(filename):
    name = Path(filename).stem
    m = re.search(r'-(\d+)&(\d+)_(\d+)&(\d+)-(\d+)&(\d+)_(\d+)&(\d+)-', name)
    if not m:
        return None
    coords = [int(m.group(i)) for i in range(1, 9)]
    return {"x1": coords[0], "y1": coords[1], "x2": coords[2], "y2": coords[3],
            "x3": coords[4], "y3": coords[5], "x4": coords[6], "y4": coords[7]}

def bbox_to_yolo(bbox, img_w, img_h):
    xs = [bbox["x1"], bbox["x2"], bbox["x3"], bbox["x4"]]
    ys = [bbox["y1"], bbox["y2"], bbox["y3"], bbox["y4"]]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    cx = ((xmin + xmax) / 2) / img_w
    cy = ((ymin + ymax) / 2) / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"

total_done = 0
total_fail = 0

for split in ["train", "val"]:
    img_dir = os.path.join(IMAGES, split)
    lbl_dir = os.path.join(LABELS, split)
    os.makedirs(lbl_dir, exist_ok=True)
    
    jpg_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    print(f"\n[{split}] 处理 {len(jpg_files)} 张图片...")
    
    done = 0
    fail = 0
    
    for i, fname in enumerate(jpg_files):
        lbl_name = fname.rsplit('.', 1)[0] + '.txt'
        lbl_path = os.path.join(lbl_dir, lbl_name)
        
        if os.path.exists(lbl_path):
            done += 1
            continue
        
        bbox = parse_ccpd_bbox(fname)
        if not bbox:
            fail += 1
            continue
        
        try:
            img_path = os.path.join(img_dir, fname)
            with Image.open(img_path) as img:
                iw, ih = img.size
            
            yolo_str = bbox_to_yolo(bbox, iw, ih)
            with open(lbl_path, 'w') as f:
                f.write(yolo_str)
            done += 1
        except Exception as e:
            fail += 1
        
        if (i + 1) % 10000 == 0:
            print(f"  ...{i+1}/{len(jpg_files)} (done={done}, fail={fail})")
    
    total_done += done
    total_fail += fail
    print(f"  完成! 成功={done}, 失败={fail}")

print(f"\n总计: 成功={total_done}, 失败={total_fail}")

with open(PROGRESS, 'w') as f:
    json.dump({"done": total_done, "fail": total_fail, "time": str(datetime.now())}, f)
print(f"进度已保存: {PROGRESS}")
