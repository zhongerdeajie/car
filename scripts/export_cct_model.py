import tensorflow as tf
import os
import sys
from pathlib import Path

# 添加fast-plate-ocr到路径，以便导入自定义层
sys.path.insert(0, r'D:\车牌识别系统\fast-plate-ocr')

# 导入自定义层和损失函数（必须在加载模型之前）
from fast_plate_ocr.train.model.layers import MaxBlurPooling2D
from fast_plate_ocr.train.model.loss import cce_loss

# 注册cce函数为自定义对象
import keras
keras.saving.register_keras_serializable(package="fast_plate_ocr")(cce_loss)

# 模型路径
MODEL_PATH = r"D:\车牌识别系统\datasets\processed\cct_mixed_training\2026-05-29_18-43-47\best.keras"
OUTPUT_DIR = r"D:\车牌识别系统\models\cct_mixed_recognizer"

print("=" * 60)
print("  导出CCT V3混合模型为SavedModel格式")
print("=" * 60)

# 检查模型文件
if not os.path.exists(MODEL_PATH):
    print(f"❌ 模型文件不存在: {MODEL_PATH}")
    exit(1)

print(f"📦 加载模型: {MODEL_PATH}")

# 加载Keras模型
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ 模型加载成功")
    print(f"  输入形状: {model.input_shape}")
    print(f"  输出形状: {model.output_shape}")
    print(f"  参数量: {model.count_params():,}")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 导出为SavedModel
    print(f"\n💾 导出模型到: {OUTPUT_DIR}")
    model.save(OUTPUT_DIR, save_format='tf')
    
    # 验证导出
    if os.path.exists(os.path.join(OUTPUT_DIR, 'saved_model.pb')):
        print("✅ SavedModel导出成功!")
        print(f"  文件结构:")
        for root, dirs, files in os.walk(OUTPUT_DIR):
            level = root.replace(OUTPUT_DIR, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f'{indent}{os.path.basename(root)}/')
            subindent = ' ' * 2 * (level + 1)
            for file in files:
                print(f'{subindent}{file}')
    else:
        print("❌ SavedModel导出失败")
        
    # 测试加载
    print(f"\n🧪 测试模型加载...")
    loaded_model = tf.keras.models.load_model(OUTPUT_DIR)
    print("✅ SavedModel加载测试通过!")
    
    print(f"\n🎉 CCT V3混合模型导出完成!")
    print(f"  保存位置: {OUTPUT_DIR}")
    
except Exception as e:
    print(f"❌ 模型导出失败: {e}")
    import traceback
    traceback.print_exc()