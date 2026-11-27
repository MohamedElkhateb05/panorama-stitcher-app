import os
import json
from io import BytesIO
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from google import genai
from google.genai import types

st.set_page_config(page_title="Vision & Gemini Panorama Studio", layout="wide")
st.title("Panorama Stitcher & Digital Image Processing Lab")
st.caption("Primary: Multi-View Panorama Stitching | Course Lab: Spatial Filters, Padding Modes, Transformations & Gemini API")

# --- 1. API Key & Fallback Model Array Setup ---
api_key = ""
try:
    api_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    api_key = ""

if not api_key:
    api_key = os.environ.get("GEMINI_API_KEY", "")

if not api_key:
    api_key = st.sidebar.text_input("Gemini API Key", type="password")

# Primary + Fallback models in priority order
GEMINI_MODEL_FALLBACKS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
]


# --- 2. Padding & Convolution Engine (Course Curriculum) ---

PADDING_MAP = {
    "1. Zero Padding (0)": "zero",
    "2. Constant Padding (Custom Value)": "constant",
    "3. Duplicate / Replicate Padding": "replicate",
    "4. Wrap Padding (Periodic)": "wrap",
    "5. Reflect Padding (Mirror)": "reflect",
}


def pad_image(img: np.ndarray, pad_h: int, pad_w: int, mode: str, const_val: int = 0) -> np.ndarray:
    """Applies exact boundary padding before kernel/mask convolution or order-statistic filtering."""
    if mode == "zero":
        return cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=0)
    elif mode == "constant":
        return cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=int(const_val))
    elif mode == "replicate":
        return cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_REPLICATE)
    elif mode == "wrap":
        return cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_WRAP)
    elif mode == "reflect":
        return cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_REFLECT)
    return img


def apply_custom_kernel(img: np.ndarray, kernel: np.ndarray, pad_mode: str, const_val: int = 0) -> np.ndarray:
    """Convolves an image with an arbitrary 2D kernel using the explicitly selected padding strategy."""
    kh, kw = kernel.shape
    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left

    if pad_mode == "zero":
        padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
    elif pad_mode == "constant":
        padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=int(const_val))
    elif pad_mode == "replicate":
        padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE)
    elif pad_mode == "wrap":
        padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_WRAP)
    else:
        padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT)

    filtered = cv2.filter2D(padded.astype(np.float32), cv2.CV_32F, kernel, borderType=cv2.BORDER_ISOLATED)
    h, w = img.shape[:2]
    return filtered[pad_top:pad_top + h, pad_left:pad_left + w]


def apply_order_filter(img: np.ndarray, ksize: int, filter_type: str, pad_mode: str, const_val: int = 0) -> np.ndarray:
    """Applies Mean/Average, Median, Max, or Min spatial filters with explicit boundary padding."""
    pad = ksize // 2
    padded = pad_image(img, pad, pad, pad_mode, const_val)
    h, w = img.shape[:2]

    if filter_type == "Mean / Average Filter":
        kernel = np.ones((ksize, ksize), dtype=np.float32) / (ksize * ksize)
        out = cv2.filter2D(padded.astype(np.float32), cv2.CV_32F, kernel, borderType=cv2.BORDER_ISOLATED)
        out = np.clip(out, 0, 255).astype(np.uint8)
    elif filter_type == "Median Filter":
        out = cv2.medianBlur(padded, ksize)
    elif filter_type == "Max Filter":
        se = np.ones((ksize, ksize), np.uint8)
        out = cv2.dilate(padded, se)
    elif filter_type == "Min Filter":
        se = np.ones((ksize, ksize), np.uint8)
        out = cv2.erode(padded, se)
    else:
        out = padded

    return out[pad:pad + h, pad:pad + w]


def build_gaussian_kernel(sigma: float) -> tuple[np.ndarray, int]:
    """
    Course Slide Formula:
    G(x,y) = (1 / (2*pi*sigma^2)) * exp(-(x^2 + y^2) / (2*sigma^2))
    Kernel size = nearest odd integer to 6 * sigma.
    """
    raw_size = int(round(6 * sigma))
    if raw_size < 3:
        raw_size = 3
    if raw_size % 2 == 0:
        raw_size += 1

    r = raw_size // 2
    ax = np.arange(-r, r + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = (1.0 / (2.0 * np.pi * (sigma ** 2))) * np.exp(-(xx ** 2 + yy ** 2) / (2.0 * (sigma ** 2)))
    kernel /= np.sum(kernel)
    return kernel, raw_size


# --- 3. Intensity Transformations & Bit-Plane Slicing (Slides 1-3) ---

def apply_intensity_transform(
    bgr_img: np.ndarray,
    method: str,
    gamma: float = 1.0,
    c_val: float = 1.0,
    s_min: float = 0.0,
    s_max: float = 255.0,
) -> np.ndarray:
    """Implements exact equations from Image Transformation, Contrast Stretching, and Gamma slides."""
    img_f = bgr_img.astype(np.float32)
    L = 256.0

    if method == "Identity: s = r":
        out = img_f

    elif method == "Negative: s = (L - 1) - r":
        out = (L - 1.0) - img_f

    elif method == "Log: s = c * log(1 + r)":
        c = (255.0 / np.log(1.0 + np.max(img_f))) if c_val <= 0 else c_val
        out = c * np.log1p(img_f)

    elif method == "Inverse Log: s = exp(r / c) - 1":
        c = (255.0 / np.log(256.0)) if c_val <= 0 else c_val
        out = np.expm1(img_f / c)

    elif method == "Power-Law: s = c * r^gamma":
        r_norm = img_f / 255.0
        out = 255.0 * c_val * np.power(r_norm, gamma)

    elif method == "Linear Contrast Stretching (Slide Formula)":
        out = np.zeros_like(img_f)
        for ch in range(3):
            r = img_f[:, :, ch]
            r_min, r_max = np.min(r), np.max(r)
            if r_max > r_min:
                out[:, :, ch] = s_min + ((r - r_min) / (r_max - r_min)) * (s_max - s_min)
            else:
                out[:, :, ch] = r

    elif method == "Gamma Stretching (Slide Formula)":
        out = np.zeros_like(img_f)
        for ch in range(3):
            r_norm = np.clip(img_f[:, :, ch] / 255.0, 0.0, 1.0)
            r_g = np.power(r_norm, gamma)
            rg_min, rg_max = np.min(r_g), np.max(r_g)
            if rg_max > rg_min:
                out[:, :, ch] = s_min + ((r_g - rg_min) / (rg_max - rg_min)) * (s_max - s_min)
            else:
                out[:, :, ch] = img_f[:, :, ch]
    else:
        out = img_f

    return np.clip(out, 0, 255).astype(np.uint8)


def bit_plane_slice(bgr_img: np.ndarray, bit: int, mode: str = "Single Bit Plane") -> np.ndarray:
    """Extracts a single bit plane (0=LSB .. 7=MSB) or reconstructs using top MSB planes."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    if mode == "Single Bit Plane":
        plane = ((gray >> bit) & 1) * 255
    else:
        mask = sum(1 << b for b in range(bit, 8))
        plane = gray & mask
    return cv2.cvtColor(plane.astype(np.uint8), cv2.COLOR_GRAY2BGR)


# --- 4. Gradient, Compass, Laplacian & Unsharp Masking (Slides 4-5) ---

def apply_edge_or_sharpen(
    bgr_img: np.ndarray,
    operator: str,
    pad_mode: str,
    const_val: int = 0,
    laplacian_variant: str = "4-Neighbor (+4 center)",
    unsharp_k: float = 1.5,
    unsharp_sigma: float = 1.5,
) -> np.ndarray:
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    if operator == "Simplest Gradient Operator":
        kx = np.array([[-1, 1]], dtype=np.float32)
        ky = np.array([[-1], [1]], dtype=np.float32)
        gx = apply_custom_kernel(gray, kx, pad_mode, const_val)
        gy = apply_custom_kernel(gray, ky, pad_mode, const_val)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        return cv2.cvtColor(np.clip(mag, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    elif operator == "Roberts Cross Operator":
        kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        gx = apply_custom_kernel(gray, kx, pad_mode, const_val)
        gy = apply_custom_kernel(gray, ky, pad_mode, const_val)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        return cv2.cvtColor(np.clip(mag, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    elif operator == "Prewitt Operator":
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
        gx = apply_custom_kernel(gray, kx, pad_mode, const_val)
        gy = apply_custom_kernel(gray, ky, pad_mode, const_val)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        return cv2.cvtColor(np.clip(mag, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    elif operator == "Sobel Operator":
        kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        gx = apply_custom_kernel(gray, kx, pad_mode, const_val)
        gy = apply_custom_kernel(gray, ky, pad_mode, const_val)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        return cv2.cvtColor(np.clip(mag, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    elif operator == "Compass Operator (8-Direction Kirsch/Robinson)":
        compass_kernels = [
            np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32),      # S
            np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]], dtype=np.float32),      # SW
            np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32),      # W
            np.array([[1, 1, 0], [1, 0, -1], [0, -1, -1]], dtype=np.float32),      # NW
            np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32),      # N
            np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]], dtype=np.float32),      # NE
            np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32),      # E
            np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]], dtype=np.float32),      # SE
        ]
        responses = [np.abs(apply_custom_kernel(gray, k, pad_mode, const_val)) for k in compass_kernels]
        max_response = np.max(np.stack(responses, axis=0), axis=0)
        return cv2.cvtColor(np.clip(max_response, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    elif operator == "Laplacian Filter (2nd Derivative)":
        kernels = {
            "4-Neighbor (+4 center)": np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32),
            "4-Neighbor (-4 center)": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32),
            "8-Neighbor (+8 center)": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
            "8-Neighbor (-8 center)": np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32),
        }
        k = kernels[laplacian_variant]
        lap = apply_custom_kernel(gray, k, pad_mode, const_val)
        return cv2.cvtColor(np.clip(np.abs(lap), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    elif operator == "Unsharp Masking":
        g_kernel, _ = build_gaussian_kernel(unsharp_sigma)
        blurred = apply_custom_kernel(bgr_img, g_kernel, pad_mode, const_val)
        orig_f = bgr_img.astype(np.float32)
        mask = orig_f - blurred
        sharpened = orig_f + unsharp_k * mask
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    return bgr_img


# --- 5. RANSAC Homography Stitching + Multi-Model Fallback Gemini Backbone ---

def ransac_stitch_pair(img_left: np.ndarray, img_right: np.ndarray, ransac_thresh: float = 4.0) -> np.ndarray:
    gray_l = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp_l, des_l = sift.detectAndCompute(gray_l, None)
    kp_r, des_r = sift.detectAndCompute(gray_r, None)

    if des_l is None or des_r is None or len(kp_l) < 4 or len(kp_r) < 4:
        raise ValueError("Not enough SIFT features detected between frames.")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(des_r, des_l, k=2)
    good_matches = [m for m, n in raw_matches if m.distance < 0.75 * n.distance]

    if len(good_matches) < 4:
        raise ValueError(f"Only {len(good_matches)} overlapping matches found (need >= 4).")

    src_pts = np.float32([kp_r[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_l[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if H is None:
        raise ValueError("RANSAC failed to converge on a valid homography.")

    h_l, w_l = img_left.shape[:2]
    h_r, w_r = img_right.shape[:2]

    corners_l = np.float32([[0, 0], [0, h_l], [w_l, h_l], [w_l, 0]]).reshape(-1, 1, 2)
    corners_r = np.float32([[0, 0], [0, h_r], [w_r, h_r], [w_r, 0]]).reshape(-1, 1, 2)
    warped_corners_r = cv2.perspectiveTransform(corners_r, H)

    all_corners = np.concatenate((corners_l, warped_corners_r), axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    tx, ty = -x_min, -y_min
    H_translation = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)

    stitched = cv2.warpPerspective(img_right, H_translation @ H, (x_max - x_min, y_max - y_min))
    stitched[ty:h_l + ty, tx:w_l + tx] = img_left
    return stitched


def generate_with_fallback(client: genai.Client, contents: list, config: types.GenerateContentConfig) -> tuple[str, str, list[dict]]:
    """Iterates through GEMINI_MODEL_FALLBACKS in order until one succeeds."""
    attempt_log = []
    last_error = None

    for model_name in GEMINI_MODEL_FALLBACKS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            attempt_log.append({"model": model_name, "status": "success"})
            return response.text, model_name, attempt_log
        except Exception as e:
            last_error = e
            attempt_log.append({"model": model_name, "status": "failed", "error": str(e)[:180]})

    raise RuntimeError(f"All fallback models failed. Last error: {last_error}")


def call_gemini_image_api(images: list[Image.Image], prompt: str, key: str, aspect_ratio: str = "16:9") -> Image.Image:
    """
    Iterates through the Free-Tier Gemini model fallback chain (gemini-3.8-flash ->
    gemini-3.6-flash -> gemini-3.5-flash-lite -> gemini-3.1-flash-lite -> gemini-2.5-flash)
    to analyze frames, compute optimal stitching/enhancement parameters, and render the result.
    """
    schema_instruction = (
        f"{prompt}\n\n"
        "Analyze the attached image(s) and return ONLY valid JSON with these keys:\n"
        "{\n"
        '  "frame_order_indices": [0, 1, ...],\n'
        '  "ransac_threshold": 4.0,\n'
        '  "gamma": 1.0,\n'
        '  "clahe_clip_limit": 2.0,\n'
        '  "sharpen_strength": 0.4,\n'
        '  "denoise_strength": 3,\n'
        '  "outpaint_black_borders": true,\n'
        '  "scene_notes": "brief description of alignment and lighting adjustments"\n'
        "}"
    )

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.2,
    )

    with genai.Client(api_key=key) as client:
        raw_text, used_model, attempt_log = generate_with_fallback(
            client=client,
            contents=[schema_instruction, *images],
            config=config,
        )

    try:
        params = json.loads(raw_text)
    except Exception:
        params = {}

    params["_active_model"] = used_model
    params["_fallback_chain_log"] = attempt_log
    st.session_state["last_gemini_analysis"] = params

    bgr_list = []
    for im in images:
        arr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        h, w = arr.shape[:2]
        if w > 1600:
            arr = cv2.resize(arr, (1600, int(h * 1600.0 / w)))
        bgr_list.append(arr)

    order = params.get("frame_order_indices", list(range(len(bgr_list))))
    if len(bgr_list) > 1 and isinstance(order, list) and sorted(order) == list(range(len(bgr_list))):
        bgr_list = [bgr_list[i] for i in order]

    if len(bgr_list) >= 2:
        thresh = float(np.clip(params.get("ransac_threshold", 4.0), 1.5, 10.0))
        try:
            canvas = bgr_list[0]
            for idx in range(1, len(bgr_list)):
                canvas = ransac_stitch_pair(canvas, bgr_list[idx], thresh)
        except Exception:
            stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
            status, pano = stitcher.stitch(bgr_list)
            if status != cv2.Stitcher_OK:
                raise RuntimeError("Could not align frames. Ensure 30-40% overlap between consecutive photos.")
            canvas = pano
    else:
        canvas = bgr_list[0].copy()

    outpaint = params.get("outpaint_black_borders", "outpaint" in prompt.lower() or "fill" in prompt.lower())
    if outpaint and len(bgr_list) >= 2:
        gray_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        black_mask = (gray_mask == 0).astype(np.uint8) * 255
        kernel = np.ones((5, 5), np.uint8)
        black_mask = cv2.dilate(black_mask, kernel, iterations=1)
        if np.any(black_mask):
            canvas = cv2.inpaint(canvas, black_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    denoise_h = int(np.clip(params.get("denoise_strength", 3), 0, 10))
    if denoise_h > 0:
        canvas = cv2.fastNlMeansDenoisingColored(canvas, None, denoise_h, denoise_h, 7, 21)

    clip_lim = float(np.clip(params.get("clahe_clip_limit", 1.8), 1.0, 4.0))
    lab = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_lim, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    canvas = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    gamma = float(np.clip(params.get("gamma", 1.0), 0.6, 1.6))
    if abs(gamma - 1.0) > 0.02:
        inv_g = 1.0 / gamma
        lut = np.array([((i / 255.0) ** inv_g) * 255 for i in range(256)], dtype=np.uint8)
        canvas = cv2.LUT(canvas, lut)

    sharp_k = float(np.clip(params.get("sharpen_strength", 0.35), 0.0, 1.5))
    if sharp_k > 0:
        blur = cv2.GaussianBlur(canvas, (0, 0), 1.5)
        canvas = cv2.addWeighted(canvas, 1.0 + sharp_k, blur, -sharp_k, 0)

    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


# --- 6. Web Interface (Phone Camera & File Upload) ---

if "frames" not in st.session_state:
    st.session_state.frames = []
if "stitched_result" not in st.session_state:
    st.session_state.stitched_result = None

tab_upload, tab_cam = st.tabs(["Upload Files (Phone / Laptop)", "Live Phone Camera"])

with tab_upload:
    files = st.file_uploader(
        "Upload 2+ overlapping images for Panorama Stitching (or 1+ image for Course Lab)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
    if files:
        st.session_state.frames = [Image.open(f).convert("RGB") for f in files]

with tab_cam:
    st.info("Capture overlapping frames from left to right (~30–40% overlap) using your phone or webcam.")
    cam_img = st.camera_input("Take Photo")
    c1, c2 = st.columns(2)
    with c1:
        if cam_img and st.button("Add Captured Frame"):
            st.session_state.frames.append(Image.open(cam_img).convert("RGB"))
            st.success(f"Added frame #{len(st.session_state.frames)}")
    with c2:
        if st.button("Reset All Frames"):
            st.session_state.frames = []
            st.session_state.stitched_result = None
            st.rerun()

imgs = st.session_state.frames
if imgs:
    st.subheader(f"Loaded Input Images ({len(imgs)})")
    cols = st.columns(min(len(imgs), 4))
    for i, im in enumerate(imgs):
        cols[i % 4].image(im, caption=f"Frame {i + 1}", use_container_width=True)

st.divider()

# ==============================================================================
# MAIN SECTION: PANORAMA STITCHING + GEMINI ENHANCEMENT
# ==============================================================================
st.header("1. Main Pipeline: Image Stitching & Gemini Enhancement")

col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    stitch_engine = st.selectbox(
        "Stitching Execution Engine",
        [
            "Hybrid: RANSAC Homography + Gemini API Enhancement",
            "Pure Gemini API: End-to-End AI Stitching & Enhancement",
        ],
    )
with col_s2:
    ransac_thresh = st.slider("RANSAC Reprojection Threshold (px)", 1.0, 10.0, 4.0, 0.5)
with col_s3:
    fill_borders = st.checkbox("Gemini Outpaint Warped Black Borders", value=True)

if st.button("Run Panorama Stitching", type="primary"):
    if len(imgs) < 2:
        st.error("Please provide at least 2 overlapping images to stitch.")
    elif not api_key and "Gemini" in stitch_engine:
        st.error("Please provide your Gemini API Key in the sidebar or Secrets.")
    else:
        try:
            if stitch_engine.startswith("Hybrid"):
                with st.spinner("Step 1/2: Computing SIFT + RANSAC Homography..."):
                    bgr_list = []
                    for im in imgs:
                        arr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
                        h, w = arr.shape[:2]
                        if w > 1600:
                            arr = cv2.resize(arr, (1600, int(h * 1600.0 / w)))
                        bgr_list.append(arr)

                    stitched_bgr = bgr_list[0]
                    for idx in range(1, len(bgr_list)):
                        stitched_bgr = ransac_stitch_pair(stitched_bgr, bgr_list[idx], ransac_thresh)

                    raw_pano_pil = Image.fromarray(cv2.cvtColor(stitched_bgr, cv2.COLOR_BGR2RGB))

                st.subheader("Intermediate: RANSAC Geometric Stitch")
                st.image(raw_pano_pil, use_container_width=True)

                with st.spinner("Step 2/2: Calling Gemini API (with Model Fallbacks) for Seam Blending, Denoising & Enhancement..."):
                    border_txt = (
                        "Naturally outpaint and fill all solid black warped border gaps around the edges. "
                        if fill_borders else "Preserve the exact warped framing. "
                    )
                    prompt = (
                        "Enhance this stitched panorama: seamlessly blend exposure and color across any vertical seam lines, "
                        "denoise sensor grain, sharpen fine details, and balance dynamic range. "
                        f"{border_txt}Keep all real-world objects geometrically accurate."
                    )
                    final_pano = call_gemini_image_api([raw_pano_pil], prompt, api_key, aspect_ratio="16:9")

            else:
                with st.spinner("Calling Gemini API (with Model Fallbacks) to Stitch & Enhance All Frames..."):
                    prompt = (
                        "Seamlessly stitch these overlapping photos from left to right into one wide, cohesive panoramic photograph. "
                        "Align overlapping structures accurately, harmonize lighting and white balance across seams, "
                        "sharpen details, and reduce noise without altering real-world objects."
                    )
                    final_pano = call_gemini_image_api(imgs, prompt, api_key, aspect_ratio="21:9")

            st.session_state.stitched_result = final_pano
            active_m = st.session_state.get("last_gemini_analysis", {}).get("_active_model", "Gemini API")
            st.subheader(f"Final Enhanced Panorama ({active_m})")
            st.image(final_pano, use_container_width=True)

            if "last_gemini_analysis" in st.session_state and st.session_state["last_gemini_analysis"]:
                with st.expander("View Gemini Fallback Chain & Scene Diagnostics"):
                    st.json(st.session_state["last_gemini_analysis"])

            buf = BytesIO()
            final_pano.save(buf, format="PNG")
            st.download_button("Download Panorama (PNG)", buf.getvalue(), "panorama_enhanced.png", "image/png")

        except Exception as e:
            st.error(f"Stitching error: {e}")

st.divider()

# ==============================================================================
# COURSE CURRICULUM LAB: SPATIAL FILTERS, PADDING, TRANSFORMATIONS & GEMINI
# ==============================================================================
st.header("2. Machine Vision Course Lab (Interactive Demo)")
st.markdown("Apply exact course operators with explicit **boundary padding**, then optionally send to **Gemini API**.")

target_source = st.radio(
    "Select Target Image for Course Operators:",
    ["Stitched Panorama (if generated)", "First Uploaded / Captured Frame"],
    horizontal=True,
)

target_pil = None
if target_source == "Stitched Panorama (if generated)" and st.session_state.stitched_result is not None:
    target_pil = st.session_state.stitched_result
elif imgs:
    target_pil = imgs[0]

if target_pil is None:
    st.info("Upload or capture at least 1 image above to test the course operators.")
else:
    target_bgr = cv2.cvtColor(np.array(target_pil), cv2.COLOR_RGB2BGR)

    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        pad_label = st.selectbox("Kernel Boundary Padding Mode", list(PADDING_MAP.keys()))
        pad_mode = PADDING_MAP[pad_label]
    with col_p2:
        const_val = st.number_input("Constant Padding Value (0–255)", min_value=0, max_value=255, value=128)

    category = st.selectbox(
        "Select Course Operation Category",
        [
            "A. Intensity Transformations & Contrast/Gamma Stretching",
            "B. Bit-Plane Slicing",
            "C. Smoothing & Order Filters (Blur, Mean/Average, Gaussian, Median, Max, Min)",
            "D. Gradient & Compass Edge Operators (Simplest, Roberts, Prewitt, Sobel, Compass)",
            "E. 2nd-Derivative & Sharpening (Laplacian Filter, Unsharp Masking)",
        ],
    )

    processed_bgr = target_bgr.copy()
    op_description = ""

    # --- Category A ---
    if category.startswith("A."):
        t_method = st.selectbox(
            "Transformation Equation",
            [
                "Identity: s = r",
                "Negative: s = (L - 1) - r",
                "Log: s = c * log(1 + r)",
                "Inverse Log: s = exp(r / c) - 1",
                "Power-Law: s = c * r^gamma",
                "Linear Contrast Stretching (Slide Formula)",
                "Gamma Stretching (Slide Formula)",
            ],
        )
        c_col1, c_col2, c_col3 = st.columns(3)
        gamma_val = c_col1.slider("Gamma (γ)", 0.04, 10.0, 1.0, 0.05)
        c_val = c_col2.number_input("Constant c (0 = auto-scale for Log)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
        s_range = c_col3.slider("Output Range [s_min, s_max]", 0, 255, (0, 255))
        processed_bgr = apply_intensity_transform(target_bgr, t_method, gamma_val, c_val, s_range[0], s_range[1])
        op_description = f"{t_method} (gamma={gamma_val}, s_min={s_range[0]}, s_max={s_range[1]})"

    # --- Category B ---
    elif category.startswith("B."):
        b_col1, b_col2 = st.columns(2)
        bit_idx = b_col1.slider("Bit Plane (0 = LSB, 7 = MSB)", 0, 7, 7)
        bp_mode = b_col2.radio("Bit-Plane Mode", ["Single Bit Plane", "Reconstruct Top MSBs (bit..7)"], horizontal=True)
        processed_bgr = bit_plane_slice(target_bgr, bit_idx, bp_mode)
        op_description = f"Bit-Plane Slicing: Bit {bit_idx} ({bp_mode})"

    # --- Category C ---
    elif category.startswith("C."):
        f_col1, f_col2, f_col3 = st.columns(3)
        f_type = f_col1.selectbox(
            "Filter Type",
            [
                "Mean / Average Filter",
                "Gaussian Filter (6σ Rule)",
                "Median Filter",
                "Max Filter",
                "Min Filter",
            ],
        )
        if f_type == "Gaussian Filter (6σ Rule)":
            sigma = f_col2.slider("Sigma (σ)", 0.5, 5.0, 1.0, 0.1)
            g_kernel, computed_ksize = build_gaussian_kernel(sigma)
            f_col3.metric("Auto Kernel Size (Nearest Odd to 6σ)", f"{computed_ksize} × {computed_ksize}")
            filtered_f = apply_custom_kernel(target_bgr, g_kernel, pad_mode, const_val)
            processed_bgr = np.clip(filtered_f, 0, 255).astype(np.uint8)
            op_description = f"Gaussian Filter (sigma={sigma}, kernel={computed_ksize}x{computed_ksize}, padding={pad_mode})"
        else:
            ksize = f_col2.selectbox("Kernel Size (k × k)", [3, 5, 7, 9, 11])
            processed_bgr = apply_order_filter(target_bgr, ksize, f_type, pad_mode, const_val)
            op_description = f"{f_type} ({ksize}x{ksize}, padding={pad_mode})"

    # --- Category D ---
    elif category.startswith("D."):
        edge_op = st.selectbox(
            "Gradient / Compass Operator",
            [
                "Simplest Gradient Operator",
                "Roberts Cross Operator",
                "Prewitt Operator",
                "Sobel Operator",
                "Compass Operator (8-Direction Kirsch/Robinson)",
            ],
        )
        processed_bgr = apply_edge_or_sharpen(target_bgr, edge_op, pad_mode, const_val)
        op_description = f"{edge_op} (padding={pad_mode})"

    # --- Category E ---
    elif category.startswith("E."):
        sharp_op = st.selectbox(
            "2nd-Derivative / Sharpening Operator",
            [
                "Laplacian Filter (2nd Derivative)",
                "Unsharp Masking",
            ],
        )
        if sharp_op == "Laplacian Filter (2nd Derivative)":
            lap_var = st.selectbox(
                "Laplacian Mask (From Lecture Slide)",
                [
                    "4-Neighbor (+4 center)",
                    "4-Neighbor (-4 center)",
                    "8-Neighbor (+8 center)",
                    "8-Neighbor (-8 center)",
                ],
            )
            processed_bgr = apply_edge_or_sharpen(target_bgr, sharp_op, pad_mode, const_val, laplacian_variant=lap_var)
            op_description = f"Laplacian Filter [{lap_var}] (padding={pad_mode})"
        else:
            u_col1, u_col2 = st.columns(2)
            u_k = u_col1.slider("Sharpening Weight (k)", 0.2, 5.0, 1.5, 0.1)
            u_sigma = u_col2.slider("Gaussian Blur σ", 0.5, 4.0, 1.5, 0.1)
            processed_bgr = apply_edge_or_sharpen(
                target_bgr, sharp_op, pad_mode, const_val, unsharp_k=u_k, unsharp_sigma=u_sigma
            )
            op_description = f"Unsharp Masking (k={u_k}, sigma={u_sigma}, padding={pad_mode})"

    processed_pil = Image.fromarray(cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB))
    res_col1, res_col2 = st.columns(2)
    res_col1.image(target_pil, caption="Before", use_container_width=True)
    res_col2.image(processed_pil, caption=f"After: {op_description}", use_container_width=True)

    b_lab1, b_lab2 = st.columns(2)
    with b_lab1:
        lab_buf = BytesIO()
        processed_pil.save(lab_buf, format="PNG")
        st.download_button("Download Filtered Image (PNG)", lab_buf.getvalue(), "course_lab_output.png", "image/png")

    with b_lab2:
        if st.button("Ask Gemini API to Perform / Refine This Operation"):
            if not api_key:
                st.error("Enter your Gemini API key in the sidebar or Secrets first.")
            else:
                with st.spinner(f"Calling Gemini API (with Model Fallbacks) for {op_description}..."):
                    gem_prompt = (
                        f"Apply the digital image processing operation '{op_description}' to the original input image "
                        "cleanly and accurately while preserving scene structure and eliminating boundary artifacts."
                    )
                    gem_lab_out = call_gemini_image_api([target_pil], gem_prompt, api_key, aspect_ratio="16:9")
                    active_m = st.session_state.get("last_gemini_analysis", {}).get("_active_model", "Gemini API")
                    st.image(gem_lab_out, caption=f"Gemini API Result ({active_m}): {op_description}", use_container_width=True)