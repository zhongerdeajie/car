"""
车牌识别API - YOLOv8检测 + 自训练CCT模型识别
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
import cv2
import numpy as np
import tensorflow as tf

app = FastAPI(title="车牌识别API - 自训练模型")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 模型全局变量
yolo_v3 = None        # YOLOv8 蓝牌检测 (CCPD2019完整260K)
yolo_green = None     # YOLOv8 绿牌检测 (CCPD2020)
plate_recognizer = None

# 字符映射表 - 必须与训练配置完全一致！
# 从 chinese_plate_config.yaml 读取: alphabet: '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
CHARS = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'


def decode_plate_prediction(pred_probs):
    """
    解码模型输出为车牌字符串
    pred_probs: shape (9, 75) - 9个字符位置，每个位置75个类别的概率
    """
    # 取每个位置概率最高的字符
    indices = np.argmax(pred_probs, axis=-1)
    
    result = []
    for idx in indices:
        if idx < len(CHARS):
            char = CHARS[idx]
            if char != '_':  # 跳过填充字符
                result.append(char)
    
    return ''.join(result)


def classify_plate(plate_text, plate_image):
    """
    车牌类型+颜色自动分类
    plate_text: 识别出的车牌文字
    plate_image: 车牌区域图像 (BGR, numpy array)
    返回: (plate_type, plate_color)
    """
    # --- 类型判断 ---
    if not plate_text or plate_text == "未识别":
        plate_type = "未知"
    else:
        first_char = plate_text[0]
        # 省份简称 → 普通车
        province_chars = set("京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津")
        # 特殊车辆前缀
        special_chars = set("警学挂使领试超")
        # 港澳出入境
        hkmc_chars = set("港澳")

        if first_char in province_chars:
            # 新能源特征: 第2位是字母A-F且总长度≥8
            if len(plate_text) >= 8 and len(plate_text) > 1 and plate_text[1] in "ABCDEF":
                plate_type = "新能源"
            else:
                plate_type = "普通车"
        elif first_char in special_chars:
            plate_type = "特殊车辆"
        elif first_char in hkmc_chars:
            plate_type = "出入境"
        else:
            plate_type = "未知"

    # --- 颜色判断 (HSV色彩空间分析) ---
    try:
        if plate_image is not None and plate_image.size > 0:
            h, w = plate_image.shape[:2]
            # 取车牌中间60%区域，避免边缘噪声
            y_start = int(h * 0.2)
            y_end = int(h * 0.8)
            x_start = int(w * 0.1)
            x_end = int(w * 0.9)
            roi = plate_image[y_start:y_end, x_start:x_end]

            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

            # 蓝色范围 (H: 100-124, S: 80-255, V: 80-255)
            blue_mask = cv2.inRange(hsv, np.array([100, 80, 80]), np.array([124, 255, 255]))
            blue_ratio = np.count_nonzero(blue_mask) / blue_mask.size

            # 黄色范围 (H: 20-40, S: 80-255, V: 80-255)
            yellow_mask = cv2.inRange(hsv, np.array([20, 80, 80]), np.array([40, 255, 255]))
            yellow_ratio = np.count_nonzero(yellow_mask) / yellow_mask.size

            # 绿色范围 (H: 35-85, S: 50-255, V: 50-255) - 新能源绿牌
            green_mask = cv2.inRange(hsv, np.array([35, 50, 50]), np.array([85, 255, 255]))
            green_ratio = np.count_nonzero(green_mask) / green_mask.size

            # 阈值判定（取占比最高的）
            threshold = 0.15
            ratios = {"蓝牌": blue_ratio, "黄牌": yellow_ratio, "绿牌": green_ratio}
            best_color = max(ratios, key=ratios.get)
            if ratios[best_color] >= threshold:
                plate_color = best_color
            else:
                plate_color = "未知"
        else:
            plate_color = "未知"
    except Exception:
        plate_color = "未知"

    return plate_type, plate_color


@app.on_event("startup")
async def load_models():
    global yolo_v3, yolo_green, plate_recognizer
    
    # 1. 加载 YOLOv8 检测模型 (双YOLO: V3蓝牌 + 绿牌检测器)
    try:
        from ultralytics import YOLO
        
        # 1a. V3原始模型 - 蓝牌/黄牌检测 (260K完整训练, mAP50=99.44%)
        yolo_v3_path = "D:/车牌识别系统/models/ccpd2019_detector/weights/best.pt"
        print(f"[加载] YOLOv8 V3 (蓝牌检测)...")
        if os.path.exists(yolo_v3_path):
            yolo_v3 = YOLO(yolo_v3_path)
            print(f"[OK] V3加载成功 (23.8MB, 260K训练)")
        else:
            print(f"[警告] V3模型不存在: {yolo_v3_path}")
        
        # 1b. 绿牌检测器 - 新能源车牌检测
        yolo_green_path = "D:/车牌识别系统/models/yolo_plate_detector/ccpd2020_green_detector-4/weights/best.pt"
        print(f"[加载] YOLOv8 绿牌检测器...")
        if os.path.exists(yolo_green_path):
            yolo_green = YOLO(yolo_green_path)
            print(f"[OK] 绿牌检测器加载成功 (23.8MB)")
        else:
            print(f"[警告] 绿牌检测器不存在: {yolo_green_path}")
            
    except ImportError:
        print("[错误] 请安装: pip install ultralytics")
    except Exception as e:
        print(f"[错误] YOLO加载失败: {e}")
    
    # 2. 加载自训练的车牌识别模型 (SavedModel格式) - V3混合版 (98.33%验证准确率)
    try:
        import tensorflow as tf
        model_path = "D:/车牌识别系统/models/cct_mixed_recognizer"
        print(f"[加载] 自训练车牌识别模型 (CCT V3 混合版)...")
        if os.path.exists(model_path):
            plate_recognizer = tf.saved_model.load(model_path)
            print("[OK] 车牌识别模型加载成功")
            print("  - 模型类型: CCT V3 (Convolutional Character Transformer)")
            print("  - 训练数据: CCPD2019(72K) + CCPD2020绿牌(9.7K) = 81K混合")
            print("  - 验证准确率: 98.33%")
        else:
            print(f"[警告] 识别模型不存在: {model_path}")
    except ImportError:
        print("[错误] 请安装: pip install tensorflow")
    except Exception as e:
        print(f"[错误] 识别模型加载失败: {e}")


def iou(box1, box2):
    """计算两个框的IoU: (x1,y1,x2,y2)"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter) if (area1 + area2 - inter) > 0 else 0

def merge_detections(dets_a, dets_b, iou_thresh=0.5):
    """合并两个YOLO的检测结果，NMS去重"""
    all_dets = dets_a + dets_b
    all_dets.sort(key=lambda x: x["confidence"], reverse=True)
    kept = []
    for det in all_dets:
        duplicate = False
        for k in kept:
            if iou(det["bbox"], k["bbox"]) > iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


@app.get("/health")
def health():
    return {
        "status": "ok",
        "yolo_v3_loaded": yolo_v3 is not None,
        "yolo_green_loaded": yolo_green is not None,
        "recognizer_loaded": plate_recognizer is not None,
        "model_type": "双YOLO(V3蓝牌+绿牌检测器) + CCT V3混合"
    }


@app.post("/api/model/predict")
async def predict(file: UploadFile = File(...)):
    if yolo_v3 is None and yolo_green is None:
        raise HTTPException(500, "YOLO模型未加载")
    
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(400, "文件为空")
    img_bgr = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    
    if img_bgr is None:
        raise HTTPException(400, "无法读取图片")
    
    h, w = img_bgr.shape[:2]
    
    try:
        # 1. 双YOLO并行检测: V3(蓝牌) + 绿牌检测器
        all_raw = []
        v3_dets = 0
        green_dets = 0
        if yolo_v3 is not None:
            results_v3 = yolo_v3(img_bgr, verbose=False)
            for result in results_v3:
                if result.boxes is None: continue
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    all_raw.append({
                        "bbox": (x1, y1, x2, y2),
                        "confidence": float(box.conf[0].cpu().numpy()),
                        "source": "v3"
                    })
                    v3_dets += 1
        
        if yolo_green is not None:
            results_green = yolo_green(img_bgr, verbose=False)
            for result in results_green:
                if result.boxes is None: continue
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    all_raw.append({
                        "bbox": (x1, y1, x2, y2),
                        "confidence": float(box.conf[0].cpu().numpy()),
                        "source": "green"
                    })
                    green_dets += 1
        
        # 2. 合并去重: 先过滤低置信度, 再按IoU>0.2保留最高置信度
        all_raw = [d for d in all_raw if d["confidence"] >= 0.15]
        all_raw.sort(key=lambda x: x["confidence"], reverse=True)
        merged = []
        for det in all_raw:
            dup = False
            for k in merged:
                if iou(det["bbox"], k["bbox"]) > 0.2:
                    dup = True
                    break
            if not dup:
                merged.append(det)
        
        print(f"[DEBUG] 双YOLO检测: V3={v3_dets} + 绿牌={green_dets}, 去重后={len(merged)}")
        
        # 3. CCT识别 + 结果组装
        detections = []
        for det in merged:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["confidence"]
            
            plate_img = img_bgr[y1:y2, x1:x2]
            if plate_img.size == 0:
                continue
            
            # CCT识别
            plate_text = ""
            if plate_recognizer is not None:
                try:
                    plate_resized = cv2.resize(plate_img, (128, 64))
                    plate_rgb = cv2.cvtColor(plate_resized, cv2.COLOR_BGR2RGB)
                    plate_input = np.expand_dims(plate_rgb.astype(np.float32), axis=0)
                    infer = plate_recognizer.signatures["serving_default"]
                    output = infer(inputs=tf.constant(plate_input))
                    plate_probs = output['plate'].numpy()[0]
                    plate_text = decode_plate_prediction(plate_probs)
                except Exception as e:
                    print(f"[WARN] 识别失败: {e}")
                    plate_text = ""
            
            if not plate_text:
                plate_text = "未识别"
            
            plate_type, plate_color = classify_plate(plate_text, plate_img)
            
            detections.append({
                "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                "confidence": round(float(conf), 4),
                "plate_number": plate_text,
                "plate_type": plate_type,
                "plate_color": plate_color,
                "source": det["source"]
            })
        
        return {
            "success": True,
            "result": {
                "filename": file.filename,
                "image_width": w,
                "image_height": h,
                "detections": detections,
                "plate_count": len(detections),
                "inference_time_ms": 0,
                "model_info": {
                    "detector": "双YOLO(V3蓝牌+绿牌检测器) + NMS合并",
                    "recognizer": "CCT V3 - 自训练 (98.33%准确率)",
                    "dataset": "CCPD2019(72K) + CCPD2020绿牌(9.7K)"
                }
            }
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"识别失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
