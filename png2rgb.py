import numpy as np
import cv2

from pathlib import Path

res = 289

import numpy as np
import cv2

from pathlib import Path

res = 289  # resolution (assuming square 289x289)

def save_rgb(png_filename, rgb_filename, w, h):
    # Load the PNG image (or any other image file)
    img = cv2.imread(png_filename, cv2.IMREAD_COLOR)

    if img is None:
        raise FileNotFoundError(f"Failed to load image: {png_filename}")

    # Resize if necessary (optional step)
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h))

    # OpenCV loads images as BGR by default
    b_plane, g_plane, r_plane = cv2.split(img)

    # Save planes sequentially (planar format)
    with open(rgb_filename, 'wb') as f:
        f.write(b_plane.tobytes())
        f.write(g_plane.tobytes())
        f.write(r_plane.tobytes())

    print(f"Saved planar RGB image to {rgb_filename}")

# Example usage
w, h = res, res
png_filename = "./pic/img_q_crop.png"
rgb_filename = "./pic/img_q_crop.rgb"

save_rgb(png_filename, rgb_filename, w, h)


