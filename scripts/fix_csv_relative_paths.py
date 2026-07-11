import csv
import os
from pathlib import Path

CSV_DIR = r'D:\车牌识别系统\datasets\processed\mixed_ccpd'
TRAIN_CSV = os.path.join(CSV_DIR, 'train_annotations.csv')
VAL_CSV = os.path.join(CSV_DIR, 'val_annotations.csv')

def rebuild_with_relative_paths(src_csv, dst_csv, csv_dir):
    count = 0
    with open(src_csv, 'r', encoding='utf-8') as fin, \
         open(dst_csv, 'w', encoding='utf-8', newline='') as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        
        header = next(reader)
        writer.writerow(header)
        
        for row in reader:
            abs_path = row[0]
            plate_text = row[1]
            
            rel_path = os.path.relpath(abs_path, csv_dir)
            rel_path = rel_path.replace('\\', '/')
            
            if os.path.exists(abs_path):
                writer.writerow([rel_path, plate_text])
                count += 1
            else:
                if count < 5:
                    print(f"  [跳过] 文件不存在: {abs_path}")
    
    return count

print("=" * 60)
print("  修复CSV路径：绝对路径 → 相对路径")
print("=" * 60)

print("\n[1/2] 处理训练集...")
train_count = rebuild_with_relative_paths(TRAIN_CSV, TRAIN_CSV + '.tmp', CSV_DIR)
os.replace(TRAIN_CSV + '.tmp', TRAIN_CSV)
print(f"  ✓ 训练集: {train_count} 条有效记录")

print("\n[2/2] 处理验证集...")
val_count = rebuild_with_relative_paths(VAL_CSV, VAL_CSV + '.tmp', CSV_DIR)
os.replace(VAL_CSV + '.tmp', VAL_CSV)
print(f"  ✓ 验证集: {val_count} 条有效记录")

print("\n" + "=" * 60)
print(f"  完成! CSV已更新为相对路径")
print(f"  CSV目录: {CSV_DIR}")
print("=" * 60)
