import csv, os

print("=" * 60)
print("  修复混合CCT CSV路径 v2")
print("=" * 60)

MIXED_DIR = r'D:\车牌识别系统\datasets\processed\mixed_ccpd'

BASE_CCPD2019 = r'D:\车牌识别系统\datasets\processed'
BASE_GREEN = r'D:\车牌识别系统\datasets\processed\green_finetune'

for csv_name in ['train_annotations.csv', 'val_annotations.csv']:
    csv_path = os.path.join(MIXED_DIR, csv_name)
    
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            img_path = row[0]
            fname = os.path.basename(img_path)
            
            # 判断来源
            if fname.startswith(('train_', 'val_', 'test_')):
                abs_path = os.path.join(BASE_GREEN, img_path)
            else:
                abs_path = os.path.join(BASE_CCPD2019, img_path)
            
            abs_path = os.path.normpath(abs_path)
            
            # 验证文件存在
            if os.path.exists(abs_path):
                rows.append([abs_path, row[1]])
            else:
                print(f"  [MISSING] {abs_path}")
    
    # 写回
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    
    print(f"  {csv_name}: {len(rows)} rows")

print("完成!")
