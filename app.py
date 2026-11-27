import os
from io import BytesIO
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from google import genai
from google.genai import types

st.set_page_config(page_title="RANSAC + Gemini Image Stitcher", layout="wide")
st.title("Panorama Stitcher & Enhancer")
st.caption("RANSAC Homography Stitching + LAB Percentile Contrast Stretching + Gemini AI Enhancement")

# --- 1. API Key Loading (Secrets -> Env -> Sidebar) ---
api_key = ""
try:
    api_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    api_key = ""

if not api_key:
    api_key = os.environ.get("GEMINI_API_KEY", "")

if not api_key:
    api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")


# --- 2. Image Processing Pipeline ---

def percentile_contrast_stretch(bgr_img: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Linear contrast stretching on the CIELAB L-channel while preserving black border masks."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    valid_pixels = l_channel[l_channel > 0]
    if valid_pixels.size == 0:
        return bgr_img

    p_low, p_high = np.percentile(valid_pixels, (low_pct, high_pct))
    if p_high <= p_low:
        return bgr_img

    l_stretched = np.clip(
        (l_channel.astype(np.float32) - p_low) * (255.0 / (p_high - p_low)),
        0,
        255,
    ).astype(np.uint8)
    l_stretched[l_channel == 0] = 0

    merged_lab = cv2.merge((l_stretched, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def ransac_stitch_pair(img_left: np.ndarray, img_right: np.ndarray, ransac_thresh: float = 4.0) -> np.ndarray:
    """Stitches two overlapping images via SIFT keypoints, Lowe's ratio test, and RANSAC homography."""
    gray_l = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp_l, des_l = sift.detectAndCompute(gray_l, None)
    kp_r, des_r = sift.detectAndCompute(gray_r, None)

    if des_l is None or des_r is None or len(kp_l) < 4 or len(kp_r) < 4:
        raise ValueError("Not enough features detected between images.")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(des_r, des_l, k=2)
    good_matches = [m for m, n in raw_matches if m.distance < 0.75 * n.distance]

    if len(good_matches) < 4:
        raise ValueError(f"Only {len(good_matches)} overlapping matches found (minimum 4 required).")

    src_pts = np.float32([kp_r[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_l[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if H is None:
        raise ValueError("RANSAC failed to converge on a valid homography matrix.")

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

    canvas_w = x_max - x_min
    canvas_h = y_max - y_min

    stitched = cv2.warpPerspective(img_right, H_translation @ H, (canvas_w, canvas_h))
    stitched[ty:h_l + ty, tx:w_l + tx] = img_left

    return stitched


def stitch_sequence(bgr_images: list[np.ndarray], ransac_thresh: float = 4.0) -> np.ndarray:
    result = bgr_images[0]
    for i in range(1, len(bgr_images)):
        result = ransac_stitch_pair(result, bgr_images[i], ransac_thresh=ransac_thresh)
    return result


def gemini_enhance_image(pil_img: Image.Image, key: str, fill_borders: bool) -> Image.Image:
    client = genai.Client(api_key=key)

    border_instruction = (
        "Naturally outpaint and fill any solid black warped border regions around the edges so the image forms a complete rectangle. "
        if fill_borders else
        "Keep the exact framing without inventing new border scenery. "
    )

    prompt = (
        "Enhance this stitched panoramic photograph: blend any visible vertical seam lines seamlessly, "
        "remove sensor noise, sharpen fine textures naturally, and balance local exposure. "
        f"{border_instruction}"
        "Do not alter or hallucinate the core objects, architecture, or geometry."
    )

    response = client.models.generate_content(
        model="gemini-3.1-flash-image-preview",
        contents=[prompt, pil_img],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(image_size="2K"),
        ),
    )

    for part in response.candidates[0].content.parts:
        if part.inline_data:
            return Image.open(BytesIO(part.inline_data.data))
    raise RuntimeError("Gemini did not return an image.")


# --- 3. Web Interface ---

if "captured_images" not in st.session_state:
    st.session_state.captured_images = []

tab_upload, tab_cam = st.tabs(["Upload Files (Phone / PC)", "Live Phone Camera Capture"])

with tab_upload:
    uploaded_files = st.file_uploader(
        "Select 2 or more overlapping images (in left-to-right order)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.session_state.captured_images = [Image.open(f).convert("RGB") for f in uploaded_files]

with tab_cam:
    st.info("Capture frame 1, then pan right with ~30–40% overlap and capture frame 2.")
    cam_photo = st.camera_input("Capture Frame")
    col1, col2 = st.columns(2)
    with col1:
        if cam_photo and st.button("Add Frame to Queue"):
            st.session_state.captured_images.append(Image.open(cam_photo).convert("RGB"))
            st.success(f"Added! Total frames: {len(st.session_state.captured_images)}")
    with col2:
        if st.button("Clear Captured Frames"):
            st.session_state.captured_images = []
            st.rerun()

st.sidebar.header("Algorithm Settings")
ransac_thresh = st.sidebar.slider("RANSAC Reprojection Threshold (px)", 1.0, 10.0, 4.0, 0.5)
low_pct = st.sidebar.slider("Contrast Stretch Low Percentile", 0.0, 10.0, 2.0, 0.5)
high_pct = st.sidebar.slider("Contrast Stretch High Percentile", 90.0, 100.0, 98.0, 0.5)
use_gemini = st.sidebar.checkbox("Run Gemini AI Enhancement", value=True)
fill_borders = st.sidebar.checkbox("AI Outpaint Warped Black Borders", value=True)

imgs = st.session_state.captured_images
if imgs:
    st.subheader(f"Input Frames ({len(imgs)})")
    cols = st.columns(len(imgs))
    for idx, im in enumerate(imgs):
        cols[idx].image(im, caption=f"Frame {idx + 1}", use_container_width=True)

    if st.button("Stitch & Enhance", type="primary"):
        if len(imgs) < 2:
            st.error("Please provide at least 2 overlapping images.")
        else:
            try:
                with st.spinner("1/3 Running SIFT + RANSAC Homography Stitching..."):
                    bgr_list = []
                    for im in imgs:
                        arr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
                        h, w = arr.shape[:2]
                        if w > 1600:
                            scale = 1600.0 / w
                            arr = cv2.resize(arr, (int(w * scale), int(h * scale)))
                        bgr_list.append(arr)

                    stitched_bgr = stitch_sequence(bgr_list, ransac_thresh=ransac_thresh)

                with st.spinner("2/3 Applying LAB Percentile Contrast Stretching..."):
                    stretched_bgr = percentile_contrast_stretch(stitched_bgr, low_pct, high_pct)
                    stretched_rgb = cv2.cvtColor(stretched_bgr, cv2.COLOR_BGR2RGB)
                    stretched_pil = Image.fromarray(stretched_rgb)

                st.subheader("Stage 1 & 2: RANSAC Stitch + Contrast Stretching")
                st.image(stretched_pil, use_container_width=True)

                final_pil = stretched_pil

                if use_gemini:
                    if not api_key:
                        st.warning("Add your Gemini API key in the sidebar or Secrets to run Stage 3.")
                    else:
                        with st.spinner("3/3 Enhancing & Outpainting with Gemini API..."):
                            final_pil = gemini_enhance_image(stretched_pil, api_key, fill_borders)
                        st.subheader("Stage 3: Gemini AI Enhanced Result")
                        st.image(final_pil, use_container_width=True)

                buf = BytesIO()
                final_pil.save(buf, format="PNG")
                st.download_button(
                    label="Download Final Image (PNG)",
                    data=buf.getvalue(),
                    file_name="stitched_enhanced.png",
                    mime="image/png",
                )

            except Exception as e:
                st.error(f"Processing error: {e}")