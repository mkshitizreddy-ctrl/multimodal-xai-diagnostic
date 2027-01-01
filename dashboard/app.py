"""
Interactive research demo (not a clinical tool).

Choose a sample or upload a chest X-ray -> see the model score, a Grad-CAM
heatmap, and what happens to the score when that region is hidden.

Run locally:
    streamlit run dashboard/app.py

Deploy: push this repo to Streamlit Community Cloud (share.streamlit.io) —
free, and deploys directly from GitHub. The trained checkpoint (too large
for a normal git repo, and gitignored here) is instead hosted on a free
Hugging Face Hub MODEL repo and downloaded automatically at startup if not
already present locally — see docs/deployment.md. Set the HF_MODEL_REPO_ID
constant below (or the HF_MODEL_REPO_ID env var / Streamlit secret) to your
own repo once you've uploaded a checkpoint there.
"""

import base64
import hashlib
import html
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml
from PIL import Image, ImageOps
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explain.counterfactual import (
    OcclusionCounterfactualExplainer,
)
from src.explain.gradcam import ChestXrayExplainer
from src.models.vision_encoder import ChestXrayVisionModel

STUDY_TITLE = (
    "Can You Trust a Near-Perfect Pneumonia Classifier? "
    "Shortcuts, Outside-Hospital Failure and Partial Repair in Children's Chest X-Rays"
)
st.set_page_config(page_title=STUDY_TITLE, layout="wide")

# Palette lives here as the single source of truth (also referenced in
# .streamlit/config.toml for Streamlit's own native widgets). Kept as a
# dict rather than scattered hex literals so the Grad-CAM/probability-bar
# colors below stay in sync with the CSS if this ever changes.
PALETTE = {
    "bg": "#0B0D0F",
    "panel": "#15181C",
    "text": "#E7E9EC",
    "muted": "#8B92A0",
    "accent": "#F0A83C",  # amber - interactive, in-range predictions
    "finding": "#E4483C",  # clinical red - reserved for an actual positive finding
    "hairline": "#22262C",
}


def _inject_theme_css():
    """Custom CSS on top of the base Streamlit dark theme (config.toml) -
    dark reading-room palette, IBM Plex Mono for technical readouts /
    Inter for prose, and the corner-bracket 'viewport' framing used
    throughout (see docs/architecture.md#dashboard-design for why)."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stMarkdown, .stMarkdown div, p, span, label {{
            font-family: 'Inter', sans-serif;
        }}

        .stApp {{
            background-color: {PALETTE["bg"]};
        }}

        /* Phones: samples two by two instead of four full-width pictures. */
        @media (max-width: 640px) {{
            .st-key-samples div[data-testid="stColumn"]:not(:last-child) {{
                min-width: calc(50% - 1rem) !important;
                flex: 1 1 calc(50% - 1rem) !important;
            }}
        }}

        .block-container {{
            padding-top: 3rem !important;
        }}

        /* Technical readout bar - model/checkpoint metadata, styled like
        a PACS viewer's study header rather than a generic app title. */
        .study-header {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            color: {PALETTE["muted"]};
            background: {PALETTE["panel"]};
            border: 1px solid {PALETTE["hairline"]};
            padding: 10px 18px;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px 24px;
            letter-spacing: 0.03em;
            margin-top: 2.4rem;
        }}

        .study-header .field .k {{
            color: {PALETTE["muted"]};
        }}

        .study-header .field .v {{
            color: {PALETTE["accent"]};
            font-weight: 600;
        }}

        h1.app-title {{
            font-family: 'Inter', sans-serif;
            font-weight: 700;
            font-size: 1.7rem;
            text-wrap: balance;
            color: {PALETTE["text"]};
            margin-bottom: 0.2rem;
        }}

        /* Corner-bracket image framing - the signature element. Every
        image the app shows (upload, Grad-CAM, counterfactual) goes
        through render_viewport() below so this stays consistent. */
        .viewport {{
            position: relative;
            background: #000;
            padding: 18px;
            border: 1px solid {PALETTE["hairline"]};
        }}

        .viewport img {{
            width: 100% !important;
            height: auto !important;
            /* Streamlit sets scale-down, which left the 224 px overlay small in a large black box. */
            object-fit: contain !important;
            display: block;
            margin: 0 auto;
        }}

        .viewport .corner {{
            position: absolute;
            width: 20px;
            height: 20px;
            border-color: {PALETTE["accent"]};
            border-style: solid;
            border-width: 0;
        }}

        .viewport .corner.tl {{ top: 5px; left: 5px; border-top-width: 2px; border-left-width: 2px; }}
        .viewport .corner.tr {{ top: 5px; right: 5px; border-top-width: 2px; border-right-width: 2px; }}
        .viewport .corner.bl {{ bottom: 5px; left: 5px; border-bottom-width: 2px; border-left-width: 2px; }}
        .viewport .corner.br {{ bottom: 5px; right: 5px; border-bottom-width: 2px; border-right-width: 2px; }}

        .viewport-caption {{
            font-size: 0.9rem;
            color: {PALETTE["text"]};
            margin: 8px 0 14px;
        }}

        .viewport-caption .metric {{
            color: {PALETTE["accent"]};
        }}

        /* Section headings */
        .section-label {{
            font-size: 1.15rem;
            font-weight: 600;
            color: {PALETTE["text"]};
            margin: 26px 0 10px;
        }}

        /* Score card: the model output as one number on a fixed 0-100% scale. */
        .score {{
            background: {PALETTE["panel"]};
            border: 1px solid {PALETTE["hairline"]};
            padding: 24px 28px 20px;
        }}

        .score .verdict {{
            font-size: 1.35rem;
            font-weight: 600;
            color: {PALETTE["text"]};
        }}

        .score .number {{
            font-size: 3.2rem;
            font-weight: 700;
            line-height: 1.15;
            color: {PALETTE["text"]};
        }}

        .score .what {{
            color: {PALETTE["muted"]};
            font-size: 0.92rem;
        }}

        .meter {{
            position: relative;
            height: 12px;
            background: {PALETTE["hairline"]};
            border-radius: 4px;
            margin: 20px 0 6px;
        }}

        .meter .fill {{
            height: 100%;
            min-width: 3px;
            border-radius: 4px;
        }}

        .meter .cut {{
            position: absolute;
            left: 50%;
            top: -5px;
            height: 22px;
            border-left: 2px solid {PALETTE["text"]};
        }}

        .meter-scale {{
            display: flex;
            justify-content: space-between;
            color: {PALETTE["muted"]};
            font-size: 0.78rem;
        }}

        .plain {{
            color: {PALETTE["muted"]};
            font-size: 0.92rem;
            margin-top: 6px;
        }}

        div[data-testid="stFileUploader"] section {{
            background-color: {PALETTE["panel"]};
            border: 1px dashed {PALETTE["hairline"]};
        }}

        div[data-testid="stAlert"] {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.85rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _pil_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_viewport(image, caption: str, metric: str | None = None, max_width: int | None = None):
    """Renders an image inside the corner-bracket 'viewport' frame, with
    a mono caption underneath. `image` can be a PIL Image or a numpy
    array (uint8 HxWx3) - both come up in this file (uploaded PIL image
    vs. the Grad-CAM/counterfactual overlays, which are numpy arrays)."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    b64 = _pil_to_base64(image)
    metric_html = f' <span class="metric">{metric}</span>' if metric else ""
    img_style = f' style="max-width:{max_width}px"' if max_width else ""
    st.markdown(
        f"""
        <div class="viewport">
            <span class="corner tl"></span><span class="corner tr"></span>
            <span class="corner bl"></span><span class="corner br"></span>
            <img src="data:image/png;base64,{b64}"{img_style} />
        </div>
        <div class="viewport-caption">{caption}{metric_html}</div>
        """,
        unsafe_allow_html=True,
    )


VISION_CHECKPOINT = "checkpoints/vision_patient_disjoint_dedup_rho_v1_0/best_model.pth"
DATA_CONFIG_PATH = "configs/data.yaml"
IMAGE_SIZE = 224
NORM_MEAN, NORM_STD = 0.5, 0.25

# Default HF Hub model repo hosting the trained checkpoint (see
# docs/deployment.md for how it got there). Env var / Streamlit secret
# below still take priority if set, so this can be overridden per-deploy
# without editing code — e.g. for a fork pointing at someone else's weights.
DEFAULT_HF_MODEL_REPO_ID = "Kshitiz151/multimodal-xai-diagnostic-weights"


def _get_hf_model_repo_id() -> str | None:
    """Reads HF_MODEL_REPO_ID from an env var first, then a Streamlit
    secret if configured — safely, since st.secrets raises (rather than
    returning None) when no secrets.toml file exists at all, which is the
    normal case for local runs and CI. Falls back to
    DEFAULT_HF_MODEL_REPO_ID rather than None, so the deployed app works
    out of the box without needing a secret set."""
    env_value = os.environ.get("HF_MODEL_REPO_ID")
    if env_value:
        return env_value
    try:
        secret_value = st.secrets.get("HF_MODEL_REPO_ID")
        if secret_value:
            return secret_value
    except Exception:
        pass
    return DEFAULT_HF_MODEL_REPO_ID


HF_MODEL_REPO_ID = _get_hf_model_repo_id()
HF_CHECKPOINT_FILENAME = "best_model.pth"

# The demo is meant to serve the patient-disjoint, deduplicated vision model
# (CBAM on, vision-only) from the latest experiment. The app checks the SHA-256 of
# whatever checkpoint it loads against this value and says so in the header, so a
# wrong or replaced file is reported as "unverified" instead of being mislabeled.
EXPECTED_CHECKPOINT_SHA256 = "b622f8c91b43f39b4e89b34b680eaeba9ab65c99591dde0dd91d35436027abd7"
MODEL_LABEL = "dedup vision"


def file_sha256(path: str) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_label(classes: list[str]) -> str:
    """Header text for the model output. The model has a single sigmoid output, so a
    one-element class list is shown as '<class> (binary)', not as a class count."""
    if len(classes) == 1:
        return f"{classes[0]} (binary)"
    return f"{len(classes)} classes"


DECISION_THRESHOLD = 0.5

# Public test-split images (source and licence: dashboard/samples/README.md). Chosen by file order, not
# by how well the model does on them.
SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLES = {
    "Normal 1": "test_0_IM-0003-0001.jpeg",
    "Normal 2": "test_0_IM-0007-0001.jpeg",
    "Pneumonia, bacterial": "test_1_person103_bacteria_488.jpeg",
    "Pneumonia, viral": "test_1_person1608_virus_2786.jpeg",
}

REPO_URL = "https://github.com/mkshitizreddy-ctrl/multimodal-xai-diagnostic"
FINDINGS_FIGURE = Path(__file__).resolve().parents[1] / "docs" / "assets" / "evidence_dark.svg"
TRANSFER_FIGURE = FINDINGS_FIGURE.with_name("transfer_dark.svg")
REPAIR_FIGURE = FINDINGS_FIGURE.with_name("repair_dark.svg")


def sample_label(name: str) -> str:
    """Dataset label of a sample; the file name records it as test_0_ (Normal) or test_1_ (Pneumonia)."""
    return "Pneumonia" if SAMPLES[name].startswith("test_1_") else "Normal"


def format_probability(p: float) -> str:
    """Percent string that never shows an uncertain score as exactly 0.0% or 100.0%."""
    if 0.0 < p < 0.001:
        return "<0.1%"
    if 0.999 < p < 1.0:
        return ">99.9%"
    return f"{p:.1%}"


def verdict_text(classes: list[str], top_prob: float, threshold: float = DECISION_THRESHOLD) -> str:
    """One-line reading of the model output. With a single sigmoid output the 'top class'
    is always that class, so the probability alone must be compared with the threshold."""
    if len(classes) != 1:
        return format_probability(top_prob)
    if top_prob >= threshold:
        return f"{format_probability(top_prob)}, at or above {threshold:g}: model predicts {classes[0]}"
    return f"{format_probability(top_prob)}, below {threshold:g}: model predicts Normal"


def score_card_html(class_name: str, prob: float, threshold: float = DECISION_THRESHOLD) -> str:
    """The single-output result: verdict, score, and a bar on a fixed 0-100% scale."""
    positive = prob >= threshold
    color = PALETTE["finding"] if positive else PALETTE["accent"]
    verdict = f"Model predicts {class_name}" if positive else "Model predicts Normal"
    side = "at or above" if positive else "below"
    return f"""
        <div class="score">
            <div class="verdict">{verdict}</div>
            <div class="number">{format_probability(prob)}</div>
            <div class="what">{class_name} score, {side} the {threshold:.0%} cut-off</div>
            <div class="meter"><div class="fill" style="width:{prob:.2%};background:{color}"></div>
            <span class="cut" style="left:{threshold:.0%}"></span></div>
            <div class="meter-scale"><span>0%</span><span>{threshold:.0%}</span><span>100%</span></div>
        </div>
        """


def outline_region(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The X-ray with the hidden region's border drawn on it (the image itself is not changed)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    amber = tuple(int(PALETTE["accent"][i : i + 2], 16) for i in (1, 3, 5))
    return cv2.drawContours(image.copy(), contours, -1, amber, 1)


@st.cache_data
def sample_thumbnail(file_name: str) -> bytes:
    """Centre square of a sample X-ray as a JPEG, so that all four previews have the same shape."""
    buffer = io.BytesIO()
    ImageOps.fit(Image.open(SAMPLES_DIR / file_name).convert("L"), (360, 360)).save(
        buffer, "JPEG", quality=85
    )
    return buffer.getvalue()


def render_findings():
    """What the study found about this score, from the figure built by scripts/make_figures.py."""
    st.markdown('<div class="section-label">Can you trust the score?</div>', unsafe_allow_html=True)
    text_col, figure_col = st.columns([2, 3], gap="large")
    with text_col:
        st.markdown(
            "**Not at another hospital.** This kind of model scores 0.997 on X-rays from its own dataset and "
            "about 0.65 on children's X-rays from Vietnam, where 0.5 is guessing. There it missed most of "
            "the pneumonia.\n\n"
            "Training on the lungs only did not help."
        )
    with figure_col:
        render_picture(
            TRANSFER_FIGURE.read_bytes(),
            "image/svg+xml",
            "Test AUROC on the model's own dataset and at an outside hospital",
        )
    text_col, figure_col = st.columns([2, 3], gap="large")
    with text_col:
        st.markdown(
            "**Repair raised the score, not the trust.** On Vietnam X-rays set aside for one final test, "
            "matching the framing and brightness lifted the score from 0.673 to 0.749. Retraining on 500 "
            "local X-rays gave 0.763. Most of the drop is still unexplained.\n\n"
            "The main heatmap check got slightly worse, and no heatmap found the disease better than one "
            "average box used for every child."
        )
    with figure_col:
        render_picture(
            REPAIR_FIGURE.read_bytes(),
            "image/svg+xml",
            "Outside score and heatmap agreement before and after repair",
        )
    text_col, figure_col = st.columns([2, 3], gap="large")
    with text_col:
        st.markdown(
            "**The high score was a weak sign.** On its own dataset, almost any part of the picture gives "
            "nearly the same result. A model that never sees outside the lungs scores as well as one that "
            "sees everything, and the file size alone scores 0.980.\n\n"
            "So a high score does not show that the model reads pneumonia in the lungs. It may be using "
            "how the images were taken and saved.\n\n"
            f"[Read the study]({REPO_URL})"
        )
    with figure_col:
        render_picture(
            FINDINGS_FIGURE.read_bytes(), "image/svg+xml", "Test AUROC by what the model was shown"
        )


def render_picture(data: bytes, mime: str, alt: str, style: str = ""):
    """A picture written into the page itself. st.image is not used because Streamlit Cloud answered its
    media links with an internal server error (December 2026), which left broken pictures."""
    source = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    st.markdown(
        f'<img src="{source}" style="width:100%;{style}" alt="{html.escape(alt)}">',
        unsafe_allow_html=True,
    )


def is_empty_heatmap(heatmap) -> bool:
    """True when a Grad-CAM map has no positive evidence (all values <= 0).
    Standard Grad-CAM applies a ReLU, so such maps are entirely zero and carry
    no spatial information; thresholding them also yields an empty mask."""
    return float(np.max(heatmap)) <= 0.0


def _download_checkpoint_from_hf_hub() -> str | None:
    """Downloads the checkpoint from a public HF Hub model repo if
    HF_MODEL_REPO_ID is configured. Returns the local path, or None if not
    configured or the download fails (caller falls back to demo mode)."""
    if not HF_MODEL_REPO_ID:
        return None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=HF_MODEL_REPO_ID,
            filename=HF_CHECKPOINT_FILENAME,
        )
    except Exception as e:
        st.warning(f"Could not download checkpoint from Hugging Face Hub ({HF_MODEL_REPO_ID}): {e}")
        return None


@st.cache_resource
def load_data_config():
    with open(DATA_CONFIG_PATH) as f:
        return yaml.safe_load(f)


@st.cache_resource
def load_vision_model():
    """Loads the trained vision-only checkpoint if present locally, else
    tries downloading it from HF Hub (for the deployed demo), else falls
    back to an untrained model so the dashboard is still explorable
    (clearly labeled as demo mode in the UI)."""
    data_cfg = load_data_config()
    classes = data_cfg["labels"]["classes"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint_path = (
        VISION_CHECKPOINT if Path(VISION_CHECKPOINT).exists() else _download_checkpoint_from_hf_hub()
    )

    if checkpoint_path is not None:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        model = ChestXrayVisionModel(
            num_classes=len(checkpoint["classes"]),
            pretrained=False,
            use_cbam=checkpoint.get("use_cbam", False),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        sha = file_sha256(checkpoint_path)
        model.checkpoint_provenance = {
            "sha256": sha,
            "verified": sha == EXPECTED_CHECKPOINT_SHA256,
            "epoch": checkpoint.get("epoch"),
        }
        return (
            model.to(device).eval(),
            checkpoint["classes"],
            device,
            True,
        )

    model = ChestXrayVisionModel(num_classes=len(classes), pretrained=False)
    return model.to(device).eval(), classes, device, False


def preprocess_image(pil_image: Image.Image) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[NORM_MEAN] * 3, std=[NORM_STD] * 3),
        ]
    )
    return transform(pil_image.convert("RGB"))


def render_probability_chart(
    classes: list[str],
    probs: np.ndarray,
) -> go.Figure:
    order = np.argsort(probs)
    fig = go.Figure(
        go.Bar(
            x=probs[order],
            y=[classes[i] for i in order],
            orientation="h",
            marker_color=[PALETTE["finding"] if p >= 0.5 else PALETTE["accent"] for p in probs[order]],
        )
    )
    fig.add_vline(
        x=0.5,
        line_dash="dash",
        line_color=PALETTE["muted"],
    )
    fig.update_layout(
        xaxis_title="Predicted probability",
        height=450,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["bg"],
        font=dict(
            family="IBM Plex Mono, monospace",
            color=PALETTE["muted"],
            size=12,
        ),
        xaxis=dict(
            gridcolor=PALETTE["hairline"],
            zerolinecolor=PALETTE["hairline"],
        ),
        yaxis=dict(gridcolor=PALETTE["hairline"]),
    )
    return fig


def render_model_details(model, classes: list[str], is_trained: bool):
    """Technical strip at the foot of the page: which model and which weights are being served."""
    checkpoint_status = "trained checkpoint" if is_trained else "random weights (demo mode)"
    cbam_status = "on" if getattr(model, "use_cbam", False) else "off"

    provenance = getattr(model, "checkpoint_provenance", None)
    if is_trained and provenance is not None:
        checkpoint_status = (
            f"{MODEL_LABEL} (sha256 verified)"
            if provenance["verified"]
            else "trained checkpoint (UNVERIFIED: not the expected file)"
        )
    weights_html = (
        '<div class="field"><span class="k">WEIGHTS&nbsp;</span>'
        f'<span class="v">{checkpoint_status}</span></div>'
    )

    output_text = output_label(classes)
    st.markdown(
        f"""
        <div class="study-header">
            <div class="field"><span class="k">MODEL&nbsp;</span><span class="v">densenet121</span></div>
            <div class="field"><span class="k">CBAM&nbsp;</span><span class="v">{cbam_status}</span></div>
            {weights_html}
            <div class="field"><span class="k">OUTPUT&nbsp;</span><span class="v">{output_text}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    _inject_theme_css()

    model, classes, device, is_trained = load_vision_model()

    st.markdown(
        f'<h1 class="app-title">{STUDY_TITLE}</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="plain">See what a pneumonia classifier says about a child\'s chest X-ray, and why its '
        "score deserves suspicion. Research demo only: not for medical decisions.</div>",
        unsafe_allow_html=True,
    )

    if not is_trained:
        st.warning(
            "⚠️ No trained checkpoint found locally, and no Hugging Face Hub "
            "checkpoint is configured (`HF_MODEL_REPO_ID`) — running with "
            "**randomly initialized weights**. Predictions below are "
            "meaningless; this mode exists so the dashboard UI is explorable "
            "without a trained model. Run `python src/train.py` locally, or "
            "see `docs/deployment.md` to configure a hosted checkpoint."
        )

    st.markdown('<div class="section-label">Choose an X-ray</div>', unsafe_allow_html=True)
    with st.container(key="samples"):
        *sample_columns, upload_column = st.columns([1] * len(SAMPLES) + [1.7], gap="medium")
    for column, (name, file_name) in zip(sample_columns, SAMPLES.items()):
        with column:
            render_picture(
                sample_thumbnail(file_name),
                "image/jpeg",
                f"Sample X-ray: {name}",
                "border-radius:8px;margin-bottom:12px",
            )
            if st.button(name, key=f"sample_{file_name}", width="stretch"):
                st.session_state["sample"] = name
    with upload_column:
        uploaded_file = st.file_uploader(
            "Or upload your own. It replaces the sample until you remove it.",
            type=["png", "jpg", "jpeg"],
        )
    sample_name = st.session_state.get("sample")

    if uploaded_file is None and sample_name is None:
        render_findings()
        render_model_details(model, classes, is_trained)
        return

    pil_image = Image.open(uploaded_file or SAMPLES_DIR / SAMPLES[sample_name])
    image_tensor = preprocess_image(pil_image)

    with torch.no_grad():
        logits = model(image_tensor.unsqueeze(0).to(device))
        probs = torch.sigmoid(logits)[0].cpu().numpy()
    top_class_idx = int(np.argmax(probs))
    top_class_name = classes[top_class_idx]
    top_prob = float(probs[top_class_idx])
    below_threshold = len(classes) == 1 and top_prob < DECISION_THRESHOLD

    st.markdown('<div class="section-label">Result</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([2, 3], gap="large")
    with col1:
        render_viewport(
            pil_image.convert("RGB"),
            "Your X-ray" if uploaded_file else f"Sample X-ray. True label: {sample_label(sample_name)}",
        )
    with col2:
        if len(classes) == 1:
            st.markdown(score_card_html(top_class_name, top_prob), unsafe_allow_html=True)
        else:
            st.plotly_chart(render_probability_chart(classes, probs), width="stretch")
        st.markdown(
            '<div class="plain">This is a model score, not the chance that a child has pneumonia.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-label">Why did the model say that?</div>', unsafe_allow_html=True)

    gradcam_explainer = ChestXrayExplainer(model, device=device)
    overlay, heatmap = gradcam_explainer.explain(image_tensor, top_class_idx)

    if is_empty_heatmap(heatmap):
        st.info(
            f"There is no heatmap for this X-ray, because no region raised the {top_class_name} score. "
            "This is common for X-rays that the model scores as clearly Normal: in the test set, every "
            "blank map had a score of 13.4% or lower. It does not mean that the model ignored the image."
        )
        render_findings()
        render_model_details(model, classes, is_trained)
        return

    result = OcclusionCounterfactualExplainer(model, gradcam_explainer, device=device).generate(
        image_tensor, top_class_idx, top_class_name
    )
    before = format_probability(result.original_probability)
    after = format_probability(result.counterfactual_probability)

    heat_col, region_col, hidden_col = st.columns(3)
    with heat_col:
        render_viewport(overlay, f"1. Red areas raised the {top_class_name} score most")
    with region_col:
        render_viewport(
            outline_region(result.original_image, result.mask), "2. The strongest area is outlined"
        )
    with hidden_col:
        render_viewport(
            result.counterfactual_image, "3. That area painted over:", metric=f"{before} → {after}"
        )

    if below_threshold:
        reading = "The score was already below the cut-off, so this only shows how sensitive it is."
    elif result.flipped:
        reading = "Hiding this area changed the prediction, so the model depends on it for this X-ray."
    else:
        reading = (
            "Hiding this area did not change the prediction, so the model does not need it for this X-ray. "
            "The heatmap alone would not have told you that."
        )
    st.markdown(f'<div class="plain">{reading}</div>', unsafe_allow_html=True)

    render_findings()
    render_model_details(model, classes, is_trained)


if __name__ == "__main__":
    main()
