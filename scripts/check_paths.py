import os
d = r'D:\车牌识别系统\datasets\processed\green_finetune'
subs = [s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))]
print('green_finetune子目录:', subs)
ci = os.path.join(d, 'cropped_images')
print('有cropped_images:', os.path.exists(ci))
if os.path.exists(ci):
    print('  images:', len(os.listdir(ci)))

# 检查processed根目录的cropped_images大小
root_ci = r'D:\车牌识别系统\datasets\processed\cropped_images'
print(f'\nprocessed/cropped_images: {len(os.listdir(root_ci))} images')