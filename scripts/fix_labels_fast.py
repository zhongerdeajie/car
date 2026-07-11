import os, json, struct
from pathlib import Path
from datetime import datetime

print("=" * 60)
print("  高效标签生成(只读JPEG头,不解码)")
print("=" * 60)

BASE = r"D:\车牌识别系统\datasets\yolo_mixed_ccpd"
IMAGES = os.path.join(BASE, "images")
LABELS = os.path.join(BASE, "labels")

def jpeg_size(filepath):
    with open(filepath, 'rb') as f:
        f.read(2)  
        while True:
            marker = f.read(2)
            if len(marker) < 2:
                return None, None
            if marker[0] != 0xFF:
                return None, None
            if marker[1] == 0xC0 or marker[1] == 0xC2:
                f.read(3)  
                h = struct.unpack('>H', f.read(2))[0]
                w = struct.unpack('>H', f.read(2))[0]
                return w, h
            elif marker[1] == 0xD8 or marker[1] == 0xD9:
                continue
            else:
                seg_len = struct.unpack('>H', f.read(2))[0]
                f.read(seg_len - 2)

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

def bbox_to_yolo(x1, y1, x2, y2, iw, ih):
    cx = ((x1 + x2) / 2) / iw
    cy = ((y1 + y2) / 2) / ih
    w = abs(x2 - x1) / iw
    h = abs(y2 - y1) / ih
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"

total_done = total_fail = 0
for split in ["train", "val"]:
    img_dir = os.path.join(IMAGES, split)
    lbl_dir = os.path.join(LABELS, split)
    os.makedirs(lbl_dir, exist_ok=True)
    
    jpg_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    existing = set(os.listdir(lbl_dir))
    todo = [f for f in jpg_files if f.rsplit('.',1)[0]+'.txt' not in existing]
    
    print(f"\n[{split}] 总计:{len(jpg_files)} 已有:{len(existing)} 待生成:{len(todo)}")
    
    done = fail = 0
    for i, fname in enumerate(todo):
        result = parse_ccpd_bbox(fname)
        if not result:
            fail += 1
            continue
        
        x1, y1, x2, y2 = result
        try:
            iw, ih = jpeg_size(os.path.join(img_dir, fname))
            if not iw or not ih:
                fail += 1
                continue
            lbl_name = fname.rsplit('.',1)[0] + '.txt'
            with open(os.path.join(lbl_dir, lbl_name), 'w') as f:
                f.write(bbox_to_yolo(x1, y1, x2, y2, iw, ih))
            done += 1
        except Exception as e:
            fail += 1
        
        if (i+1) % 5000 == 0:
            print(f'  [{i+1}/{len(todo)}] ok={done} fail={fail}', flush=True)
    
    total_done += done
    total_fail += fail
    print(f"  => ok={done}, fail={fail}")

with open(os.path.join(BASE, "label_progress.json"), 'w') as f:
    json.dump({"done": total_done, "fail": total_fail, "time": str(datetime.now())}, f)
print(f"\n总计 ok={total_done} fail={total_fail}")
