from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import shutil

debug_img_dir = Path("./crop")
save_img_dir = Path("./crop_png")
KEEP_SOURCE_INFO = True
save_ext = "jpg"
YVU = True

def load_rgb(filename, w, h):
    with open(filename, 'rb') as f:
        rgb = np.frombuffer(f.read(), dtype=np.uint8)

    b_plane = rgb[:w * h].reshape(h, w)
    g_plane = rgb[w * h: 2 * w * h].reshape(h, w)
    r_plane = rgb[2 * w * h:].reshape(h, w)



    bgr = cv2.merge([b_plane, g_plane, r_plane])

    return bgr


def load_yuv420sp(filename, w, h, YVU=True):
    with open(filename, 'rb') as f:
        yuv = np.frombuffer(f.read(), dtype=np.uint8)

    size = len(yuv)
    assert (h *3//2) * w == size, "something wrong"

    # convert to RGB
    yuv_reshape = yuv.reshape((h *3//2), w)  # h * 1.5, w
    if YVU:
        bgr = cv2.cvtColor(yuv_reshape, cv2.COLOR_YUV2BGR_NV21)
    else:
        bgr = cv2.cvtColor(yuv_reshape, cv2.COLOR_YUV2BGR_NV12)

    return bgr


def load_gray(filename, w, h):
    with open(filename, 'rb') as f:
        gray = np.frombuffer(f.read(), dtype=np.uint8)

    gray = gray.reshape(h, w)

    return gray


debug_img_paths = list(debug_img_dir.glob("*"))
total_num = len(debug_img_paths)
print(f"we have {total_num} to be processed.")

if save_img_dir.exists():
    shutil.rmtree(save_img_dir)
save_img_dir.mkdir(exist_ok=True, parents=True)
for sub_folder in ["rbg", "yuv", "gray"]:
    (save_img_dir / sub_folder).mkdir(exist_ok=True, parents=True)
                   

for img_path in tqdm(debug_img_paths, total=total_num):
    # img_name: "xxx_<frame_index>_<crop_index>_<width>_<height>.<format>"
    frame_index = int(img_path.stem.split("_")[1])
    crop_index = int(img_path.stem.split("_")[2])
    if crop_index ==3:
        print("debug")
    w = int(img_path.stem.split("_")[3])
    h = int(img_path.stem.split("_")[4])
    ext = img_path.suffix
    if ext == ".rgb":
        sub_folder = "rgb"
        img = load_rgb(str(img_path), w, h)
    elif ext == ".yuv":
        sub_folder = "yuv"
        img = load_yuv420sp(str(img_path), w, h, YVU)
    elif ext == ".gray":
        sub_folder = "gray"
        img = load_gray(str(img_path), w, h)

    if KEEP_SOURCE_INFO:
        save_name = f"{img_path.stem}.{save_ext}"
    else:
        save_name = f"{frame_index:08d}_{crop_index:02d}.{save_ext}"
    save_path = save_img_dir / sub_folder /  save_name
    cv2.imwrite(str(save_path), img)