import os, csv, json
from datetime import datetime

print("=" * 60)
print("  Step 3: 合并CCT混合数据集")
print("  CCPD2019(蓝黄72K) + CCPD2020绿牌(9.7K)")
print("=" * 60)

BASE = r"D:\车牌识别系统\datasets\processed"
OUT_DIR = os.path.join(BASE, "mixed_ccpd")
os.makedirs(OUT_DIR, exist_ok=True)

PROGRESS = os.path.join(OUT_DIR, "merge_progress.json")

def count_csv(path):
    with open(path, 'r', encoding='utf-8') as f:
        return sum(1 for _ in csv.reader(f)) - 1

def merge_csvs(out_path, sources, label):
    print(f"\n[{label}] 合并中...")
    total = 0
    with open(out_path, 'w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        header_written = False
        for src_path, name in sources:
            if not os.path.exists(src_path):
                print(f"  [跳过] {name} 不存在: {src_path}")
                continue
            n = count_csv(src_path)
            print(f"  {name}: {n} 条")
            with open(src_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader)
                if not header_written:
                    writer.writerow(header)
                    header_written = True
                for row in reader:
                    writer.writerow(row)
                    total += 1
    print(f"  => {label} 总计: {total} 条")
    return total

train_total = merge_csvs(
    os.path.join(OUT_DIR, "train_annotations.csv"),
    [
        (os.path.join(BASE, "train_annotations.csv"), "CCPD2019蓝黄"),
        (os.path.join(BASE, "green_finetune", "train_annotations.csv"), "CCPD2020绿牌"),
    ],
    "训练集"
)

val_total = merge_csvs(
    os.path.join(OUT_DIR, "val_annotations.csv"),
    [
        (os.path.join(BASE, "val_annotations.csv"), "CCPD2019蓝黄"),
        (os.path.join(BASE, "green_finetune", "val_annotations.csv"), "CCPD2020绿牌"),
    ],
    "验证集"
)

progress = {
    "train_count": train_total,
    "val_count": val_total,
    "time": str(datetime.now()),
    "output_dir": OUT_DIR
}
with open(PROGRESS, 'w', encoding='utf-8') as f:
    json.dump(progress, f, ensure_ascii=False, indent=2)

print(f"\n{'='*60}")
print(f"  混合数据集准备完成!")
print(f"  训练: {train_total:,} 条")
print(f"  验证: {val_total:,} 条")
print(f"  输出: {OUT_DIR}")
print(f"{'='*60}")
