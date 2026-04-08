import os
import cv2
import torch
import gradio as gr
import yaml
from model.esrgan_model import init_esrgan_model, process_frame

# -------------------------- 加载配置 --------------------------
def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
config = load_config()

# -------------------------- 初始化文件夹 --------------------------
for d in ["inputs", "outputs", "weights", "logs"]:
    os.makedirs(d, exist_ok=True)

# -------------------------- 加载模型 --------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = init_esrgan_model(scale=2, device=device)  # 只加载一个，不报错

# -------------------------- 视频增强 --------------------------
def video_enhance(video_file, scale):
    cap = cv2.VideoCapture(video_file)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nw, nh = int(w * scale), int(h * scale)

    out_path = "outputs/enhanced_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (nw, nh))
    
    model.target_scale = scale

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        enhanced = process_frame(frame, model)
        out.write(enhanced)

    cap.release()
    out.release()
    return out_path, "✅ 工业级增强完成"

# -------------------------- 图片增强（老照片修复） --------------------------
def image_enhance(img, scale):
    model.target_scale = scale
    output = process_frame(img, model)
    return output, "✅ 老照片修复完成"

# -------------------------- WebUI 界面 --------------------------
with gr.Blocks(title="工业级老照片修复系统") as demo:
    gr.Markdown("""
    # 🎞️ 工业级老照片修复系统
    ## 专业级 | 去划痕 | 去噪 | 人脸超清修复 | 细节还原
    """)

    with gr.Tabs():
        with gr.TabItem("📸 老照片修复"):
            in_img = gr.Image(type="numpy", label="上传老照片")
            img_scale = gr.Radio([2, 4], value=2, label="修复倍率")
            out_img = gr.Image(label="修复后")
            img_status = gr.Textbox()
            img_btn = gr.Button("开始工业级修复", variant="primary")
            img_btn.click(image_enhance, [in_img, img_scale], [out_img, img_status])

        with gr.TabItem("🎬 视频增强"):
            in_video = gr.Video(format="mp4")
            scale_opt = gr.Radio([2, 4], value=2)
            out_video = gr.Video()
            status = gr.Textbox()
            btn = gr.Button("开始视频增强")
            btn.click(video_enhance, [in_video, scale_opt], [out_video, status])

# -------------------------- 启动（AutoDL 端口 6006） --------------------------
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=6008,
        share=False,
        max_threads=4
    )