import csv, os

print("=" * 60)
print("  重建混合CCT CSV (从原始CSV重新合并)")
print("=" * 60)

OUT_DIR = r'D:\车牌识别系统\datasets\processed\mixed_ccpd'
os.makedirs(OUT_DIR, exist_ok=True)

# CCPD2019源数据
CCPD2019_TRAIN = r'D:\车牌识别系统\datasets\processed\train_annotations.csv'
CCPD2019_VAL = r'D:\车牌识别系统\datasets\processed\val_annotations.csv'

# 绿牌源数据
GREEN_TRAIN = r'D:\车牌识别系统\datasets\processed\green_finetune\train_annotations.csv'
GREEN_VAL = r'D:\车牌识别系统\datasets\processed\green_finetune\val_annotations.csv'

# 基础路径
BASE_CCPD2019 = r'D:\车牌识别系统\datasets\processed'
BASE_GREEN = r'D:\车牌识别系统\datasets\processed\green_finetune'

def process_csv(src_path, base_dir, out_path, label):
    rows = []
    with open(src_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            rel_path = row[0]
            abs_path = os.path.join(base_dir, rel_path)
            abs_path = os.path.normpath(abs_path)
            if os.path.exists(abs_path):
                rows.append([abs_path, row[1]])
            else:
                print(f"  [MISSING] {abs_path}")
    
    # 追加模式写入
    file_exists = os.path.exists(out_path)
    with open(out_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['image_path', 'plate_text'])
        writer.writerows(rows)
    
    print(f"  {label}: {len(rows)} rows -> {out_path}")
    return len(rows)

# 训练集
out_train = os.path.join(OUT_DIR, 'train_annotations.csv')
if os.path.exists(out_train):
    os.remove(out_train)
total = 0
total += process_csv(CCPD2019_TRAIN, BASE_CCPD2019, out_train, 'CCPD2019训练')
total += process_csv(GREEN_TRAIN, BASE_GREEN, out_train, '绿牌训练')
print(f"  训练集总计: {total} rows\n")

# 验证集
out_val = os.path.join(OUT_DIR, 'val_annotations.csv')
if os.path.exists(out_val):
    os.remove(out_val)
total = 0
total += process_csv(CCPD2019_VAL, BASE_CCPD2019, out_val, 'CCPD2019验证')
total += process_csv(GREEN_VAL, BASE_GREEN, out_val, '绿牌验证')
print(f"  验证集总计: {total} rows\n")

print("完成!")
