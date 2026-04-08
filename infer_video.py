import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from model.esrgan_model import init_esrgan_model
from argparse import ArgumentParser

def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='input video path')
    parser.add_argument('--output', type=str, required=True, help='output video path')
    parser.add_argument('--scale', type=int, default=2, help='upscale factor')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    return args

def process_frame(frame, model):
    # ========== 去划痕、斑点 ==========
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 18)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.dilate(mask, kernel, iterations=1)
        frame = cv2.inpaint(frame, mask, 2, cv2.INPAINT_TELEA)
    except:
        pass

    # ========== 模型修复（护眼版GFPGAN） ==========
    output, _ = model.enhance(frame, outscale=model.target_scale)

    # ========== 轻度自然润色 ==========
    blur = cv2.GaussianBlur(output, (0, 0), 0.2)
    output = cv2.addWeighted(output, 1.05, blur, -0.05, 0)
    return output

def main():
    args = parse_args()
    print("Loading model...")
    model = init_esrgan_model(scale=args.scale, device=args.device)

    # 打开视频
    cap = cv2.VideoCapture(args.input)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 输出视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width * args.scale, height * args.scale))

    print(f"Processing video: {args.input}")
    pbar = tqdm(total=total_frames)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output_frame = process_frame(frame, model)
        out.write(output_frame)
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()
    print("Done! Output saved to:", args.output)

if __name__ == '__main__':
    main()