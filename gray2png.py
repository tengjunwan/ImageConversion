import numpy as np
import cv2

from pathlib import Path

res = 289

def load_gray(filename, w, h):
    with open(filename, 'rb') as f:
        gray = np.frombuffer(f.read(), dtype=np.uint8)
    gray = gray[:w * h].reshape(h, w)

    if gray.max() == 1:
        gray = (gray * 255).astype(np.uint8)

    return gray

w, h = res, res
load_name = "./mask_save.gray"
save_name = "./mask_save.png"
print(f"load from: {load_name}")
img = load_gray(load_name, w, h)
print(f"save as: {save_name}")
cv2.imwrite(save_name, img)