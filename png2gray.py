import numpy as np
import cv2
from pathlib import Path

res = 289  # image resolution (square mask, 289x289)

def save_gray(png_filename, gray_filename, w, h):
    # Load image in grayscale mode
    img = cv2.imread(png_filename, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Failed to load image: {png_filename}")

    # Resize if needed
    if img.shape != (h, w):
        img = cv2.resize(img, (w, h))

    # normalize 255 to 1
    img = (img / 255).astype(np.uint8)

    # Save the gray data directly to file (1 channel)
    with open(gray_filename, 'wb') as f:
        f.write(img.tobytes())

    print(f"Saved grayscale image to {gray_filename}")

# Example usage
w, h = res, res
png_filename = "./pic/mask.png"
gray_filename = "./pic/mask.gray"

save_gray(png_filename, gray_filename, w, h)
