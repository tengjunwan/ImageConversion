from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import shutil

debug_img_dir = Path("./frame")
save_img_dir = Path("./frame_png")
KEEP_SOURCE_INFO = True
save_ext = "jpg"
YVU = False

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


def load_yuv420sp_my_math(filename, w, h, YVU=True):
    """
    Read a YUV420SP (NV21 if YVU=True, NV12 if False) file of size w×h
    and convert it to a BGR uint8 image using the explicit integer math:
        R = (256*Y + 359*(V-128)) >> 8
        G = (256*Y - 88*(U-128) - 183*(V-128)) >> 8
        B = (256*Y + 454*(U-128)) >> 8
    """
    # ---- read & basic checks ----
    with open(filename, "rb") as f:
        buf = f.read()
    arr = np.frombuffer(buf, dtype=np.uint8)
    expected = w * h * 3 // 2
    assert arr.size == expected, f"size mismatch: got {arr.size}, expected {expected}"

    # ---- split planes ----
    Y = arr[: w * h].reshape(h, w)
    UV = arr[w * h :].reshape(h // 2, w)  # interleaved 2 channels, width-wise

    # reshape interleaved chroma to (h/2, w/2, 2)
    UV_2 = UV.reshape(h // 2, w // 2, 2)

    # pick channels depending on layout
    if YVU:  # NV21: VU VU ...
        V_sub = UV_2[..., 0]
        U_sub = UV_2[..., 1]
    else:    # NV12: UV UV ...
        U_sub = UV_2[..., 0]
        V_sub = UV_2[..., 1]

    # upsample U,V to Y size by 2x2 replication
    U = U_sub.repeat(2, axis=0).repeat(2, axis=1)
    V = V_sub.repeat(2, axis=0).repeat(2, axis=1)

    # coefficients (BT.709-like set you showed, scaled by 256)
    # AIPP coefficients
    coeff_r0c0 = 256   
    coeff_r0c1 = 0     
    coeff_r0c2 = 359
    coeff_r1c0 = 256
    coeff_r1c1 = -88
    coeff_r1c2 = -183
    coeff_r2c0 = 256
    coeff_r2c1 = 454
    coeff_r2c2 = 0

    input_bias_0 = 0
    input_bias_1 = 128
    input_bias_2 = 128

    # ---- integer math per your matrix (scaled by 256) ----
    # cast to int32 to avoid overflow
    Y_i = Y.astype(np.int32) - input_bias_0
    U_i = U.astype(np.int32) - input_bias_1
    V_i = V.astype(np.int32) - input_bias_2

    R = (coeff_r0c0 * Y_i + coeff_r0c1 * U_i + coeff_r0c2 * V_i) >> 8
    G = (coeff_r1c0 * Y_i + coeff_r1c1 * U_i + coeff_r1c2 * V_i) >> 8
    B = (coeff_r2c0 * Y_i + coeff_r2c1 * U_i + coeff_r2c2 * V_i) >> 8

    # clamp and stack to BGR uint8
    R = np.clip(R, 0, 255).astype(np.uint8)
    G = np.clip(G, 0, 255).astype(np.uint8)
    B = np.clip(B, 0, 255).astype(np.uint8)

    bgr = np.dstack([B, G, R])  # HxWx3, BGR order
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
for sub_folder in ["rgb", "yuv", "gray"]:
    (save_img_dir / sub_folder).mkdir(exist_ok=True, parents=True)
                   

for img_path in tqdm(debug_img_paths, total=total_num):
    frame_index = int(img_path.stem.split("_")[1])
    w = int(img_path.stem.split("_")[2])
    h = int(img_path.stem.split("_")[3])
    ext = img_path.suffix
    if ext == ".rgb":
        sub_folder = "rgb"
        img = load_rgb(str(img_path), w, h)
    elif ext == ".yuv":
        sub_folder = "yuv"
        # img = load_yuv420sp(str(img_path), w, h, YVU)
        img = load_yuv420sp_my_math(str(img_path), w, h, YVU)
    elif ext == ".gray":
        sub_folder = "gray"
        img = load_gray(str(img_path), w, h)

    if KEEP_SOURCE_INFO:
        save_name = f"{img_path.stem}.{save_ext}"
    else:
        save_name = f"{frame_index:08d}.{save_ext}"
    save_path = save_img_dir / sub_folder /  save_name
    cv2.imwrite(str(save_path), img)