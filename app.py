import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import av
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# ============================
# 1. 页面配置
# ============================
st.set_page_config(page_title="AI 情绪检测 (RAF-DB 专业版)", page_icon="😎")
st.title("😎 情绪检测 (RAF-DB 专业版)")
st.write("已启用：RAF-DB 模型 + 对比度增强 + 实时概率条")


# ============================
# 2. 加载模型 (核心修改：换成 RAF-DB)
# ============================
@st.cache_resource
def load_model():
    device = torch.device("cpu")

    # 定义模型结构
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(model.last_channel, 7)

    # ⚠️【关键修改】这里改用了 RAF-DB 模型，它的准确率更高！
    # 请确保你的目录下有这个文件，如果没有，改回 FER2013 的名字
    model_path = "MobileNetV2_RAF-DB_best.pt"

    try:
        checkpoint = torch.load(model_path, map_location=device)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"✅ 成功加载模型: {model_path}")
    except FileNotFoundError:
        st.error(f"❌ 找不到文件: {model_path}。请检查文件名是否正确！")
        return None, None
    except Exception as e:
        st.error(f"❌ 模型加载出错: {e}")
        return None, None

    model.eval()
    return model, device


# 加载人脸检测器
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
model, device = load_model()

# ============================
# 3. 定义预处理
# ============================
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # RAF-DB 也是基于 ImageNet 预训练的，保留标准化通常更好
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 标签顺序 (通常 ImageFolder 加载都是字母顺序)
classes = [
    'Angry (生气)',  # 0
    'Disgust (厌恶)',  # 1
    'Fear (恐惧)',  # 2
    'Happy (开心)',  # 3
    'Neutral (中性)',  # 4
    'Sad (悲伤)',  # 5
    'Surprise (惊讶)'  # 6
]


# ============================
# 4. 视频处理逻辑 (增加增强算法)
# ============================
class VideoProcessor(VideoTransformerBase):
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        if model is None or face_cascade.empty():
            return img

        # 1. 转灰度检测人脸
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # 画框
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # === 核心优化区域 ===
            face_roi = img[y:y + h, x:x + w]

            # A. 转灰度
            face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

            # B. 【新增】直方图均衡化：增强对比度，让五官更清晰
            face_gray = cv2.equalizeHist(face_gray)

            # C. 转回 RGB (伪装成 3 通道喂给模型)
            face_rgb = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2RGB)

            # D. 预测
            pil_img = Image.fromarray(face_rgb)
            input_tensor = preprocess(pil_img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)[0]
                confidence, predicted_idx = torch.max(probs, 0)

            # === 可视化 ===
            # 头顶标签
            label = f"{classes[predicted_idx.item()]} {confidence.item() * 100:.0f}%"
            cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # 左上角调试条
            y_offset = 40
            cv2.putText(img, "REAL-TIME PROBS:", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            for i, prob in enumerate(probs):
                score = prob.item()
                cls_name = classes[i].split(' ')[0]
                color = (0, 255, 0) if i == predicted_idx else (0, 0, 255)

                # 文字
                text = f"{cls_name}: {score * 100:.1f}%"
                cv2.putText(img, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                # 进度条 (最大长度 150)
                bar_len = int(score * 150)
                cv2.rectangle(img, (130, y_offset - 10), (130 + bar_len, y_offset), color, -1)
                y_offset += 20

        return img


# ============================
# 5. 启动 WebRTC
# ============================
if model is not None:
    webrtc_streamer(
        key="emotion-detection",
        video_processor_factory=VideoProcessor,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={"video": True, "audio": False}
    )
else:
    st.error("❌ 模型加载失败，请检查 .pt 文件是否存在！")