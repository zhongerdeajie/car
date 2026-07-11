import os
import shutil
import json
from pathlib import Path
from datetime import datetime

print("=" * 60)
print("  Step 1: 准备混合YOLO数据集")
print("  CCPD2019(蓝黄) + CCPD2020(绿牌)")
print("=" * 60)

BASE = r"D:\车牌识别系统\datasets"
MIXED_DIR = os.path.join(BASE, "yolo_mixed_ccpd")
IMAGES_DIR = os.path.join(MIXED_DIR, "images")
TRAIN_DIR = os.path.join(IMAGES_DIR, "train")
VAL_DIR = os.path.join(IMAGES_DIR, "val")
TEST_DIR = os.path.join(IMAGES_DIR, "test")

LABELS_DIR = os.path.join(MIXED_DIR, "labels")
TRAIN_LABELS = os.path.join(LABELS_DIR, "train")
VAL_LABELS = os.path.join(LABELS_DIR, "val")

PROGRESS_FILE = os.path.join(MIXED_DIR, "progress.json")

def save_progress(stage, data):
    os.makedirs(MIXED_DIR, exist_ok=True)
    with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump({"stage": stage, "data": data, "timestamp": str(datetime.now())}, f, ensure_ascii=False, indent=2)
    print(f"  [保存] 进度: {stage}")

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def parse_ccpd_filename(filename):
    name = Path(filename).stem
    parts = name.split('-')
    if len(parts) < 10:
        return None
    coords = parts[4].split('&')
    if len(coords) < 8:
        return None
    try:
        x1, y1 = int(float(coords[0])), int(float(coords[1]))
        x2, y2 = int(float(coords[2])), int(float(coords[3]))
        x3, y3 = int(float(coords[4])), int(float(coords[5]))
        x4, y4 = int(float(coords[6])), int(float(coords[7]))
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "x3": x3, "y3": y3, "x4": x4, "y4": y4}
    except:
        return None

def make_yolo_label(bbox, img_w, img_h):
    xs = [bbox["x1"], bbox["x2"], bbox["x3"], bbox["x4"]]
    ys = [bbox["y1"], bbox["y2"], bbox["y3"], bbox["y4"]]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    cx = ((xmin + xmax) / 2) / img_w
    cy = ((ymin + ymax) / 2) / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"

for d in [TRAIN_DIR, VAL_DIR, TEST_DIR, TRAIN_LABELS, VAL_LABELS]:
    os.makedirs(d, exist_ok=True)

progress = load_progress()
stage = progress["stage"] if progress else "start"
print(f"  当前阶段: {stage}")

if stage == "done":
    print("  [跳过] 已完成!")
else:
    total_copied = 0
    
    if stage == "start":
        print("\n--- 阶段A: 复制CCPD2019蓝黄牌数据 ---")
        src_train = os.path.join(BASE, "yolo_ccpd2019", "images", "train")
        src_val = os.path.join(BASE, "yolo_ccpd2019", "images", "val")
        
        count = 0
        for src_dir, dst_dir, label_dir in [(src_train, TRAIN_DIR, TRAIN_LABELS), (src_val, VAL_DIR, VAL_LABELS)]:
            if os.path.exists(src_dir):
                files = [f for f in os.listdir(src_dir) if f.endswith('.jpg')]
                for i, fname in enumerate(files):
                    src_file = os.path.join(src_dir, fname)
                    dst_file = os.path.join(dst_dir, fname)
                    if not os.path.exists(dst_file):
                        shutil.copy2(src_file, dst_file)
                    bbox = parse_ccpd_filename(fname)
                    if bbox:
                        from PIL import Image
                        try:
                            img = Image.open(src_file)
                            iw, ih = img.size
                            label_content = make_yolo_label(bbox, iw, ih)
                            label_name = fname.rsplit('.', 1)[0] + '.txt'
                            with open(os.path.join(label_dir, label_name), 'w') as lf:
                                lf.write(label_content)
                        except:
                            pass
                    count += 1
                    if (i + 1) % 5000 == 0:
                        print(f"    ...已复制 {i+1}/{len(files)} ({fname})")
                total_copied += len(files)
        
        print(f"  [完成] CCPD2019复制了 {total_copied} 张图片")
        save_progress("ccpd2019_done", {"ccpd2019_count": total_copied})
    
    if stage in ["start", "ccpd2019_done"]:
        print("\n--- 阶段B: 复制CCPD2020绿牌数据 ---")
        green_base = os.path.join(BASE, "CCPD2020", "CCPD2020", "ccpd_green")
        
        green_count = 0
        for split_name, src_subdir, dst_dir, label_dir in [
            ("train", "train", TRAIN_DIR, TRAIN_LABELS),
            ("val", "val", VAL_DIR, VAL_LABELS),
            ("test", "test", TEST_DIR, VAL_LABELS),
        ]:
            src_dir = os.path.join(green_base, src_subdir)
            if not os.path.exists(src_dir):
                print(f"  [警告] 不存在: {src_dir}")
                continue
            
            files = [f for f in os.listdir(src_dir) if f.endswith('.jpg')]
            for i, fname in enumerate(files):
                src_file = os.path.join(src_dir, fname)
                dst_file = os.path.join(dst_dir, f"green_{split_name}_{fname}")
                
                if not os.path.exists(dst_file):
                    shutil.copy2(src_file, dst_file)
                
                bbox = parse_ccpd_filename(fname)
                if bbox:
                    from PIL import Image
                    try:
                        img = Image.open(src_file)
                        iw, ih = img.size
                        label_content = make_yolo_label(bbox, iw, ih)
                        label_name = f"green_{split_name}_{fname.rsplit('.', 1)[0]}.txt"
                        with open(os.path.join(label_dir, label_name), 'w') as lf:
                            lf.write(label_content)
                    except:
                        pass
                
                green_count += 1
                if (i + 1) % 1000 == 0:
                    print(f"    ...{split_name}: 已处理 {i+1}/{len(files)}")
            
            print(f"  {split_name}: {len(files)} 张绿牌 → {dst_dir}")
        
        save_progress("ccpd2020_done", {"green_count": green_count})
    
    print("\n--- 创建 dataset.yaml ---")
    yaml_content = f"""path: {MIXED_DIR.replace(os.sep, '/')}
train: images/train
val: images/val
test: images/test

nc: 1
names: ['license_plate']
"""
    yaml_path = os.path.join(MIXED_DIR, "dataset.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"  [OK] {yaml_path}")
    
    save_progress("done", {"status": "complete"})
    
    print("\n" + "=" * 60)
    print("  混合数据集准备完成!")
    print("=" * 60)

for split_name, d in [("train", TRAIN_DIR), ("val", VAL_DIR), ("test", TEST_DIR)]:
    n_img = len([f for f in os.listdir(d) if f.endswith('.jpg')])
    n_lbl = len(os.listdir(os.path.join(LABELS_DIR, split_name)))
    print(f"  {split_name}: {n_img} 图片, {n_lbl} 标签")

print(f"\n输出目录: {MIXED_DIR}")
