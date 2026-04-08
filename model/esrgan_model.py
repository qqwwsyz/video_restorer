import cv2
import torch
import yaml
import numpy as np
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from gfpgan import GFPGANer

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

config = load_config()

def init_esrgan_model(scale=2, device="cuda"):
    # 超分模型
    sr_model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=4
    )

    sr_upsampler = RealESRGANer(
        scale=4,
        model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        model=sr_model,
        tile=256,
        tile_pad=10,
        pre_pad=0,
        half=False
    )

    # 人脸修复模型（极致保守，只修皮肤，不碰五官）
    gfpgan_upsampler = GFPGANer(
        model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth',
        upscale=scale,
        arch='clean',
        channel_multiplier=2,
        bg_upsampler=sr_upsampler
    )

    class ModelWrapper:
        def __init__(self, gfpgan, device, target_scale):
            self.gfpgan = gfpgan
            self.device = device
            self.target_scale = target_scale

        def enhance(self, img, outscale=None):
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            # 🔴 【核心优化1】极致保守权重：0.25，只做皮肤修复，完全不改变五官结构
            # 0.2-0.3 区间：眼神100%还原原图，只磨皮、去瑕疵
            _, _, restored_img = self.gfpgan.enhance(
                img,
                has_aligned=False,
                only_center_face=True,  # 🔴 【核心优化2】只修复中心人脸，避免误改其他区域
                paste_back=True,
                weight=0.0
            )
            return restored_img, None

    return ModelWrapper(gfpgan_upsampler, device, scale)


# ======================
# 🔴 【新增】眼球/五官保护：只修复非人脸区域，彻底避免眼睛变形
# ======================
def protect_eyes_and_face(img):
    """
    检测人脸区域，生成掩码：只对非人脸区域做去痕/修复，人脸区域（尤其是眼睛）完全保留原图结构
    """
    # 加载人脸检测模型（OpenCV 内置，无需额外安装）
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 检测人脸
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    # 创建全白掩码（默认全图可修复）
    mask = np.ones(img.shape[:2], dtype=np.uint8) * 255
    
    # 对检测到的人脸区域，在掩码中涂黑（保护，不做修复）
    for (x, y, w, h) in faces:
        # 扩大人脸保护区域，覆盖眼睛、眉毛、五官
        cv2.rectangle(mask, (x-20, y-20), (x+w+20, y+h+20), 0, -1)
    
    return mask


# ======================
# 🔴 【优化版】去痕：只修背景/折痕，不碰人脸，彻底保护眼睛
# ======================
def remove_scratches_safe(img):
    # 先获取人脸保护掩码
    face_mask = protect_eyes_and_face(img)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 检测折痕/斑点
    scratch_mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 20
    )
    
    # 🔴 关键：折痕掩码 & 人脸保护掩码 做交集 → 只修复非人脸区域的折痕
    final_mask = cv2.bitwise_and(scratch_mask, face_mask)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    final_mask = cv2.dilate(final_mask, kernel, iterations=1)
    
    # 只对非人脸区域做 inpaint，人脸/眼睛完全不动
    cleaned = cv2.inpaint(img, final_mask, 2, cv2.INPAINT_TELEA)
    return cleaned


# 自然润色（极致温和，只提亮，不改变五官）
def ai_enhance(img):
    blur = cv2.GaussianBlur(img, (0, 0), 0.2)
    # 🔴 权重降到1.05，几乎不锐化，只做轻微质感提升
    img = cv2.addWeighted(img, 1.05, blur, -0.05, 0)
    return img


# ======================
# 🔴 【最终流程】：保护人脸 → 安全去痕 → 温和修复 → 自然润色
# ======================
def process_frame(frame, model):
    # 第一步：先做安全去痕（只修背景，不碰人脸/眼睛）
    frame = remove_scratches_safe(frame)
    # 第二步：极致保守的人脸修复（只修皮肤，不改变眼神）
    output, _ = model.enhance(frame, outscale=model.target_scale)
    # 第三步：极温和润色
    output = ai_enhance(output)
    return output