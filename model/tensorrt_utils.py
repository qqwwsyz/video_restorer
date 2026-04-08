import os
import torch
import cv2
import numpy as np
import yaml

# 已清空，避免报错，需要时再开启
def build_trt_engine(model, scale=2, device="cuda"):
    return None

def trt_infer(engine, frame, scale):
    return frame