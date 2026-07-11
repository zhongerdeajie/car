import requests, json

BLUE_TEST = r"D:\车牌识别系统\datasets\CCPD2019\ccpd_np\1005.jpg"
GREEN_TEST = r"D:\车牌识别系统\datasets\yolo_mixed_ccpd_subset\images\val\green_val_311819444444444445-91_268-95&431_687&632-662&632_96&584_95&431_687&453-1_0_3_33_33_24_24_32-132-531.jpg"

URL = "http://localhost:8002/api/model/predict"

for name, path in [("蓝牌", BLUE_TEST), ("绿牌", GREEN_TEST)]:
    print(f"\n{'='*50}")
    print(f"  测试: {name}")
    print(f"{'='*50}")
    try:
        with open(path, 'rb') as f:
            resp = requests.post(URL, files={'file': f})
        print(f"  Status: {resp.status_code}")
        result = resp.json()
        print(f"  完整响应: {json.dumps(result, indent=2, ensure_ascii=False)}")
        print(f"  置信度: {result.get('confidence', 'null')}")
        print(f"  车牌类型: {result.get('plate_type', 'null')}")
        print(f"  检测框: {result.get('bbox', 'null')}")
    except Exception as e:
        print(f"  ❌ 错误: {e}")
