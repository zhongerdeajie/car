import requests, json

URL = "http://localhost:8002/api/model/predict"

# 测试多张蓝牌
tests = [
    ("蓝牌1", r"D:\车牌识别系统\datasets\CCPD2019\ccpd_np\112.jpg"),
    ("蓝牌2", r"D:\车牌识别系统\datasets\CCPD2019\ccpd_np\210.jpg"),
    ("蓝牌3", r"D:\车牌识别系统\datasets\yolo_mixed_ccpd_subset\images\val\0034-0_3-298&497_388&529-386&529_298&529_300&497_388&497-0_0_6_25_27_24_23-39-6.jpg"),
    ("绿牌2", r"D:\车牌识别系统\datasets\yolo_mixed_ccpd_subset\images\val\green_val_306869357638888889-93_256-108&443_584&588-577&588_129&564_108&443_584&477-0_0_3_24_32_31_32_27-73-291.jpg"),
    ("绿牌3", r"D:\车牌识别系统\datasets\yolo_mixed_ccpd_subset\images\val\green_val_3047578125-97_91-148&445_496&583-486&583_152&534_148&445_496&496-0_0_3_17_24_33_27_26-141-121.jpg"),
]

for name, path in tests:
    print(f"\n{'='*50}")
    print(f"  {name}: {path.split(chr(92))[-1][:60]}")
    print(f"{'='*50}")
    try:
        with open(path, 'rb') as f:
            resp = requests.post(URL, files={'file': (path.split(chr(92))[-1], f, 'image/jpeg')})
        result = resp.json()
        if result.get('success') and result['result']['detections']:
            for det in result['result']['detections']:
                print(f"  ✅ {det['plate_number']:>10} | {det['plate_type']:>5}·{det['plate_color']} | 置信度: {det['confidence']:.1%}")
        else:
            print(f"  ⚠️ 未检测到车牌")
            print(f"  Status: {resp.status_code}")
    except Exception as e:
        print(f"  ❌ {e}")
