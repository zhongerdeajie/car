import sys, os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
sys.path.insert(0, r'D:\车牌识别系统\fast-plate-ocr')

import tensorflow as tf
from fast_plate_ocr.train.model.layers import MaxBlurPooling2D

MODEL_PATH = r"D:\车牌识别系统\datasets\processed\cct_mixed_training\2026-05-29_18-43-47\best.keras"
OUTPUT_DIR = r"D:\车牌识别系统\models\cct_mixed_recognizer"

print("=" * 60)
print("  导出CCT V3混合模型为SavedModel")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={'MaxBlurPooling2D': MaxBlurPooling2D},
    compile=False
)
print(f"  输入: {model.input_shape}")
print(f"  输出: {[o.shape for o in model.outputs]}")
print(f"  参数量: {model.count_params():,}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.export(OUTPUT_DIR)

if os.path.exists(os.path.join(OUTPUT_DIR, 'saved_model.pb')):
    print(f"\n✅ SavedModel导出成功!")
    for root, dirs, files in os.walk(OUTPUT_DIR):
        level = root.replace(OUTPUT_DIR, '').count(os.sep)
        print(f"{'  ' * level}{os.path.basename(root)}/")
        for file in files:
            print(f"{'  ' * (level + 1)}{file} ({os.path.getsize(os.path.join(root,file))/1024:.0f}KB)")
else:
    print("\n❌ 导出失败")
