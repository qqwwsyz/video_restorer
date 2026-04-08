import os
import cv2
import torch
import logging
from tqdm import tqdm
from model.esrgan_model import init_esrgan_model, process_frame
from config import load_config

config = load_config()
logging.basicConfig(
    filename=os.path.join(config["path"]["log_dir"], "image_restorer.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def process_image(input_path, output_path, scale=2, device="cuda"):
    """图片修复主函数"""
    if not os.path.exists(input_path):
        logging.error(f"输入图片不存在：{input_path}")
        raise FileNotFoundError(f"输入图片不存在：{input_path}")
    
    # 加载图片
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        logging.error(f"无法读取图片：{input_path}")
        raise RuntimeError(f"无法读取图片：{input_path}")
    
    # 加载模型
    model = init_esrgan_model(scale=scale, device=device)
    
    # 处理图片
    output_img = process_frame(img, model)
    
    # 保存图片
    cv2.imwrite(output_path, output_img)
    logging.info(f"图片修复完成！保存至：{output_path}")
    print(f"✅ 图片修复完成！保存至：{output_path}")

def batch_process_image(input_dir=config["path"]["input_dir"], output_dir=config["path"]["output_dir"]):
    """批量处理图片"""
    os.makedirs(output_dir, exist_ok=True)
    img_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
    imgs = [f for f in os.listdir(input_dir) if os.path.splitext(f)[1].lower() in img_extensions]
    
    if not imgs:
        logging.warning(f"输入文件夹 {input_dir} 中未找到图片文件")
        print(f"❌ 输入文件夹 {input_dir} 中未找到图片文件")
        return
    
    model = init_esrgan_model(scale=config["model"]["scale"], device="cuda" if torch.cuda.is_available() else "cpu")
    pbar = tqdm(total=len(imgs), desc="批量修复图片")
    for img in imgs:
        input_path = os.path.join(input_dir, img)
        output_name = f"enhanced_{os.path.splitext(img)[0]}.png"
        output_path = os.path.join(output_dir, output_name)
        try:
            img_cv = cv2.imread(input_path, cv2.IMREAD_COLOR)
            output_img = process_frame(img_cv, model)
            cv2.imwrite(output_path, output_img)
            pbar.update(1)
        except Exception as e:
            logging.error(f"处理图片 {img} 失败：{str(e)}")
            print(f"❌ 处理图片 {img} 失败：{str(e)}")
    pbar.close()
    print(f"\n✅ 批量图片修复完成！共处理 {len(imgs)} 张图片，保存至：{output_dir}")

if __name__ == "__main__":
    os.makedirs(config["path"]["log_dir"], exist_ok=True)
    # 单图片处理
    # process_image(
    #     input_path="inputs/test.jpg",
    #     output_path="outputs/enhanced.jpg",
    #     scale=4,
    #     device="cuda"
    # )
    
    # 批量图片处理
    batch_process_image()