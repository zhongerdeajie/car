import sys, os, shutil
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
sys.path.insert(0, r'D:\车牌识别系统\fast-plate-ocr')

import tensorflow as tf
from fast_plate_ocr.train.model.layers import MaxBlurPooling2D

MODEL_PATH = r"D:\车牌识别系统\datasets\processed\cct_mixed_training\2026-05-29_18-43-47\best.keras"
TMP_MODEL = r"D:\temp_export_dir"
OUTPUT_DIR = r"D:\cct_mixed_recognizer"

# 清理旧目录
shutil.rmtree(TMP_MODEL, ignore_errors=True)
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)

print("=" * 60)
print("  CCT V3 混合模型 -> SavedModel")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={'MaxBlurPooling2D': MaxBlurPooling2D},
    compile=False
)
print(f"  输入: {model.input_shape}")
print(f"  输出: {[(o.name, o.shape) for o in model.outputs]}")
print(f"  参数量: {model.count_params():,}")

# 先存为 .keras 临时文件
model.save(TMP_MODEL + '.keras')
print(f"  暂存: {TMP_MODEL}.keras")

# 用 tf.saved_model.save 直接导出
@tf.function
def serving_fn(inputs):
    return {'plate': model(inputs, training=False)}

tf.saved_model.save(model, OUTPUT_DIR, signatures={
    'serving_default': serving_fn.get_concrete_function(
        tf.TensorSpec(shape=[None, 64, 128, 3], dtype=tf.float32, name='inputs')
    )
})

if os.path.exists(os.path.join(OUTPUT_DIR, 'saved_model.pb')):
    print(f"\n✅ SavedModel导出成功!")
    for root, dirs, files in os.walk(OUTPUT_DIR):
        level = root.replace(OUTPUT_DIR, '').count(os.sep)
        print(f"{'  ' * level}{os.path.basename(root)}/")
        for file in files:
            fp = os.path.join(root, file)
            print(f"{'  ' * (level + 1)}{file} ({os.path.getsize(fp)/1024:.0f}KB)")
else:
    print("\n❌ 导出失败")
