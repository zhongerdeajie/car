import csv, os

print("=" * 60)
print("  修复混合CCT CSV路径 (相对→绝对)")
print("=" * 60)

MIXED_DIR = r'D:\车牌识别系统\datasets\processed\mixed_ccpd'

# 原始数据基础路径
BASE_CCPD2019 = r'D:\车牌识别系统\datasets\processed'
BASE_GREEN = r'D:\车牌识别系统\datasets\processed\green_finetune'

for csv_name in ['train_annotations.csv', 'val_annotations.csv']:
    csv_path = os.path.join(MIXED_DIR, csv_name)
    fixed_path = os.path.join(MIXED_DIR, csv_name.replace('.csv', '_fixed.csv'))
    
    fixed_count = 0
    missing_count = 0
    with open(csv_path, 'r', encoding='utf-8') as fin, open(fixed_path, 'w', newline='', encoding='utf-8') as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        writer.writerow(next(reader))  # header
        
        for row in reader:
            img_path = row[0]
            # 判断来源: 绿牌文件名以train_或val_或test_开头
            fname = os.path.basename(img_path)
            if fname.startswith(('train_', 'val_', 'test_')):
                # 绿牌数据 → green_finetune目录
                abs_path = os.path.join(BASE_GREEN, img_path)
            else:
                # CCPD2019蓝黄 → processed目录
                abs_path = os.path.join(BASE_CCPD2019, img_path)
            abs_path = os.path.normpath(abs_path)
            
            if os.path.exists(abs_path):
                row[0] = abs_path
                writer.writerow(row)
                fixed_count += 1
            else:
                missing_count += 1
    
    # 替换原文件
    os.replace(fixed_path, csv_path)
    print(f"  {csv_name}: {fixed_count} fixed, {missing_count} missing")

print(f"\n完成! 输出: {MIXED_DIR}")