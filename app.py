"""
CityScape Image Segmentation – 2-Page Streamlit App
Page 1 : Training plots + test-set scores
Page 2 : Upload images → GT mask + Predicted mask
"""

import os, sys, json
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

# ── Pull shared symbols from train.py (same directory) ──────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import (UNet, NUM_CLASSES, IMG_H, IMG_W,
                   SAVE_DIR, NORM_MEAN, NORM_STD)

# PIL resampling compatibility
try:
    _BILINEAR = Image.Resampling.BILINEAR
    _NEAREST  = Image.Resampling.NEAREST
except AttributeError:
    _BILINEAR = Image.BILINEAR   # type: ignore[attr-defined]
    _NEAREST  = Image.NEAREST    # type: ignore[attr-defined]

# ── Paths ─────────────────────────────────────────────────────────────
PLOTS_DIR  = os.path.join(SAVE_DIR, 'plots')
SAMPLE_DIR = os.path.join(SAVE_DIR, 'samples')
RESULTS    = os.path.join(SAVE_DIR, 'test_results.json')
MODEL_PATH = os.path.join(SAVE_DIR, 'best_model.pth')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── Helpers ───────────────────────────────────────────────────────────
def _get_cmap():
    try:
        return plt.colormaps['tab20'].resampled(NUM_CLASSES)
    except Exception:
        return plt.cm.get_cmap('tab20', NUM_CLASSES)  # type: ignore[attr-defined]


def label_to_rgb(label_arr: np.ndarray) -> np.ndarray:
    """Convert H×W class-index array → H×W×3 uint8."""
    cmap     = _get_cmap()
    norm_arr = label_arr.astype(float) / max(NUM_CLASSES - 1, 1)
    rgba     = cmap(norm_arr)          # H×W×4 float [0,1]
    return (rgba[:, :, :3] * 255).astype(np.uint8)


# ── Load model once (cached) ─────────────────────────────────────────
@st.cache_resource(show_spinner="Loading segmentation model …")
def load_model():
    m = UNet(in_ch=3, num_classes=NUM_CLASSES)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    m.load_state_dict(state)
    m = m.to(DEVICE)
    m.eval()
    return m


# ── Predict ───────────────────────────────────────────────────────────
def predict(model, pil_img: Image.Image) -> np.ndarray:
    """Return H×W numpy class-index array."""
    norm  = transforms.Normalize(NORM_MEAN, NORM_STD)
    img_r = pil_img.resize((IMG_W, IMG_H), _BILINEAR)
    img_t = norm(transforms.ToTensor()(img_r)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img_t)
        pred   = logits.argmax(1).squeeze(0).cpu().numpy()
    return pred


# ═════════════════════════════════════════════════════════════════════
# PAGE 1 – Training Results
# ═════════════════════════════════════════════════════════════════════
def page_training_results():
    st.title("📊 Training Results – CityScape Segmentation")
    st.markdown("---")

    # ── Scores ───────────────────────────────────────────────────────
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            res = json.load(f)

        st.subheader("🏆 Test Set Scores")
        col1, col2 = st.columns(2)
        col1.metric(
            label="mIOU  (Test Set)",
            value=f"{res['miou']:.4f}",
            delta="✅ Above 0.48" if res['miou']  > 0.48 else "⚠️ Below 0.48"
        )
        col2.metric(
            label="mDice (Test Set)",
            value=f"{res['mdice']:.4f}",
            delta="✅ Above 0.48" if res['mdice'] > 0.48 else "⚠️ Below 0.48"
        )
        st.markdown("---")
    else:
        st.error(f"❌  `{RESULTS}` not found.  Please run `python train.py` first.")

    # ── Plots ─────────────────────────────────────────────────────────
    plots = [
        ('loss_curve.png',  '📉 Training & Validation Loss'),
        ('miou_curve.png',  '📈 mIOU During Training'),
        ('mdice_curve.png', '📈 mDice During Training'),
    ]
    for fname, title in plots:
        path = os.path.join(PLOTS_DIR, fname)
        if os.path.exists(path):
            st.subheader(title)
            st.image(path, use_container_width=True)
            st.markdown("---")
        else:
            st.warning(f"Plot not found: `{path}`  — run training first.")


# ═════════════════════════════════════════════════════════════════════
# PAGE 2 – Prediction
# ═════════════════════════════════════════════════════════════════════
def page_prediction():
    st.title("🔍 Segmentation Prediction")
    st.write(
        "Upload **up to 4 images** from the test set.  \n"
        "The app will display the **Input Image**, "
        "**Ground-Truth Mask** (pre-saved from training), "
        "and the **Model's Predicted Mask**."
    )
    st.markdown("---")

    # Load model
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at `{MODEL_PATH}`. Run `python train.py` first.")
        return
    model = load_model()

    # Load sample info (GT lookup by filename stem)
    sample_info: dict = {}
    info_path = os.path.join(SAMPLE_DIR, 'info.json')
    if os.path.exists(info_path):
        with open(info_path) as f:
            sample_info = json.load(f)

    uploaded = st.file_uploader(
        "📂  Upload images (PNG / JPG)",
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        help="Pick up to 4 images from your test set folder."
    )

    # ── If nothing uploaded → show pre-saved examples ─────────────────
    if not uploaded:
        st.info("No images uploaded yet.  Showing pre-saved test samples below.")
        stems = list(sample_info.keys())[:4]
        if not stems:
            st.warning(
                "No pre-saved samples found.  "
                "Run `python train.py` to generate them."
            )
            return
        for stem in stems:
            info   = sample_info[stem]
            img_p  = os.path.join(SAMPLE_DIR, info['img'])
            gt_p   = os.path.join(SAMPLE_DIR, info['gt'])
            pred_p = os.path.join(SAMPLE_DIR, info['pred'])
            _render_row(stem, img_p, gt_p, pred_p, from_saved=True)
        return

    # ── Process uploaded images ───────────────────────────────────────
    for uf in uploaded[:4]:
        stem = os.path.splitext(uf.name)[0]
        pil  = Image.open(uf).convert('RGB')

        # Predict
        pred_labels = predict(model, pil)
        pred_rgb    = label_to_rgb(pred_labels)

        # GT lookup by filename stem
        gt_rgb = None
        if stem in sample_info:
            gt_path = os.path.join(SAMPLE_DIR, sample_info[stem]['gt'])
            if os.path.exists(gt_path):
                gt_rgb = np.array(Image.open(gt_path).convert('RGB'))

        _render_row(uf.name, pil, gt_rgb, pred_rgb, from_saved=False)


def _render_row(title, img, gt, pred, from_saved: bool):
    st.subheader(f"🖼️  {title}")
    col1, col2, col3 = st.columns(3)

    if from_saved:
        # img / gt / pred are all file paths (strings)
        col1.image(img,  caption="Input Image",         use_container_width=True)
        col2.image(gt,   caption="Ground-Truth Mask",   use_container_width=True)
        col3.image(pred, caption="Predicted Mask",      use_container_width=True)
    else:
        # img is PIL, gt is np.ndarray or None, pred is np.ndarray
        col1.image(img,  caption="Input Image",         use_container_width=True)
        if gt is not None:
            col2.image(gt,   caption="Ground-Truth Mask",   use_container_width=True)
        else:
            col2.info(
                "GT mask not in pre-saved samples.\n\n"
                "Upload images by their **original filename** from the test set "
                "to match the saved GT."
            )
        col3.image(pred, caption="Predicted Mask",      use_container_width=True)
    st.markdown("---")


# ═════════════════════════════════════════════════════════════════════
# APP ENTRY POINT
# ═════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CityScape Segmentation",
    page_icon="🏙️",
    layout="wide",
)

st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/1/10/"
    "PyTorch_logo_icon.svg/200px-PyTorch_logo_icon.svg.png",
    width=60
)
st.sidebar.title("🏙️ CityScape\nSegmentation")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    options=["📊 Page 1 – Training Results",
             "🔍 Page 2 – Prediction"],
)

if page == "📊 Page 1 – Training Results":
    page_training_results()
else:
    page_prediction()
