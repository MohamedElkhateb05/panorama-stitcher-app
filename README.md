<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Google%20Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini API">
  <img src="https://img.shields.io/badge/License-MIT-2EA043?style=for-the-badge" alt="MIT License">
</p>

<h1 align="center">Panorama Stitcher &amp; Digital Image Processing Lab</h1>

<p align="center">
  Stitch overlapping phone photos into one panorama with SIFT + RANSAC, clean it up with the Gemini image API,<br>
  and run the classic image-processing operators from the course on the same page.
</p>

<p align="center">
  <a href="https://panorama-stitcher-app-pixacxbqv5ozkhkfjmzxtg.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit" height="45">
  </a>
</p>

---

## Live demo

**https://panorama-stitcher-app-pixacxbqv5ozkhkfjmzxtg.streamlit.app/**

Open it on a laptop, or on a phone to shoot the frames with the rear camera and stitch them without leaving the browser. The Gemini parts need an API key (see [Configuration](#configuration)); everything in the course lab runs with no key.

It runs on Streamlit Community Cloud's free tier, so the first visit after a quiet spell can take 20-30 seconds to wake the app.

## What it does

The app has two halves, and both run on whatever image you load.

**1. Panorama pipeline.** Load 2+ overlapping photos (JPG, PNG or WEBP, up to 200 MB each, shot 30-40% overlapping), and the app:

- matches frames with **SIFT** descriptors and a brute-force L2 matcher, keeping pairs that pass **Lowe's 0.75 ratio test**
- fits a **homography with RANSAC** per pair, translates the canvas so nothing is cropped at negative coordinates, and pastes each frame onto the running result
- falls back to OpenCV's built-in `Stitcher(PANORAMA)` if the manual chain can't converge on a frame
- hands the raw stitch to **Gemini**, which returns a JSON block of tuning parameters (frame order, RANSAC threshold, gamma, CLAHE clip limit, sharpen and denoise strength, whether to fill the warped borders) and a rendered, seam-blended image
- post-processes that image: inpainting of the solid black border wedges, non-local-means denoising, CLAHE on the LAB luminance channel, gamma correction and unsharp masking
- lets you download the result as PNG

Two engines are selectable: **Hybrid** (RANSAC geometry first, then Gemini for blending and enhancement, 16:9 out) and **Pure Gemini** (all frames sent to the model for end-to-end stitching, 21:9 out).

**2. Course lab.** Pick an operator, pick a boundary padding mode, see before/after side by side, and optionally ask Gemini to redo the operation from scratch. Download any result as PNG.

## Course lab operators

| Category | Implemented as |
| --- | --- |
| **Padding modes** | Zero, constant (custom value 0-255), replicate, wrap, reflect. Applied explicitly by the app's own convolution and order-filter code, not silently by OpenCV |
| **Intensity transforms** | Identity, negative `(L-1)-r`, log `c·log(1+r)`, inverse log `exp(r/c)-1`, power-law `c·r^γ`, linear contrast stretching, gamma stretching |
| **Bit-plane slicing** | Any single plane 0-7, or reconstruction from a range of top planes |
| **Smoothing and order filters** | Mean/average, Gaussian (kernel size auto-set to the nearest odd integer to 6σ, per the course formula), median, max, min |
| **First-derivative edges** | Simplest gradient, Roberts cross, Prewitt, Sobel, and an 8-direction compass operator (Kirsch/Robinson), each magnitude = `√(gx²+gy²)` |
| **Second-derivative and sharpening** | Laplacian with the four classic masks (+4, -4, +8, -8 center), and unsharp masking with adjustable weight `k` and blur σ |

## How the pipeline runs

```mermaid
flowchart LR
    A[Upload or phone camera] --> B{Engine}
    B -->|Hybrid| C[SIFT + ratio test]
    C --> D[RANSAC homography per pair]
    D --> E[Warp, translate, composite]
    E -->|fails| F[OpenCV Stitcher fallback]
    E --> G[Gemini: blend, fill borders, enhance]
    F --> G
    B -->|Pure Gemini| G
    G --> H[Inpaint borders, denoise, CLAHE, gamma, sharpen]
    H --> I[Preview + PNG download]
```

## Gemini model fallback chain

Free-tier keys hit per-model quota fast, so every call walks a priority list until one model answers:

`gemini-3.8-flash` → `gemini-3.6-flash` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-2.5-flash`

The list lives in `GEMINI_MODEL_FALLBACKS` at the top of `app.py`; reorder or extend it to match the models your key can use. The expander under a finished panorama shows which model answered and what each earlier one returned, which makes quota failures easy to read.

## Configuration

The key is read from `st.secrets` first, then the `GEMINI_API_KEY` environment variable, then the sidebar password box.

For local runs, create `.streamlit/secrets.toml` (already gitignored):

```toml
GEMINI_API_KEY = "your-key-here"
```

Get a key from [Google AI Studio](https://aistudio.google.com/apikey). On Streamlit Community Cloud, paste the same line into **Settings → Secrets**.

## Run locally

```bash
git clone https://github.com/MohamedElkhateb05/panorama-stitcher-app.git
cd panorama-stitcher-app
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` pins nothing, so a fresh install gets current Streamlit, `opencv-python-headless`, `google-genai`, NumPy and Pillow.

`packages.txt` lists the two Debian libraries Streamlit Cloud needs for OpenCV (`libgl1`, `libglib2.0-0`). A local Linux install that complains about missing shared libraries needs the same two.

## Deploy

Streamlit Community Cloud, pointed at this repo, `app.py` as the entry point. `requirements.txt` and `packages.txt` are picked up automatically. Add `GEMINI_API_KEY` in the app's Secrets so visitors don't have to paste their own.

## Project structure

```
panorama-stitcher-app/
├── app.py             # the whole app: stitching, filters, Gemini calls, UI
├── requirements.txt   # Python dependencies
├── packages.txt       # system libraries for Streamlit Cloud (OpenCV)
├── LICENSE            # MIT
└── .gitignore         # secrets, caches, venvs
```

Everything is in `app.py`, in labelled sections: padding and convolution engine, intensity transforms, bit-plane slicing, gradient and sharpening operators, the RANSAC stitcher, the Gemini client with its fallback chain, and the Streamlit UI.

## Notes and limits

- **Overlap matters more than frame count.** Below roughly 30% overlap the matcher finds too few correspondences and throws; four to five frames is the practical ceiling before accumulated warp error shows at the edges.
- **Frames are downscaled to 1600 px wide** before stitching, which keeps the homography cheap and the free-tier Gemini calls inside their image size limits.
- **Gemini output is generative**, so the enhanced panorama can smooth or invent fine texture. The geometric stitch in the Hybrid engine is the truthful part; treat the AI pass as a finishing step, not a measurement.
- **Free-tier quota** is the usual failure mode. The fallback chain absorbs it, and the diagnostics expander tells you when every model is exhausted.

## License

MIT. See [LICENSE](LICENSE).

---

Built for the Machine Vision course lab, Mechatronics Engineering, Ain Shams University.
