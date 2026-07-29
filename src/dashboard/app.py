from __future__ import annotations

import streamlit as st
import numpy as np
from PIL import Image

from src.application.dashboard import DashboardApplication
from src.dashboard.components.uploader import render_uploader


# ---------------------------------------------------------------------------
# Custom CSS — minimal, clean, professional
# ---------------------------------------------------------------------------

def _load_css() -> None:
    """Inject minimal custom CSS for a clean professional look."""
    st.markdown(
        """
        <style>
        /* === Global === */
        .main .block-container {
            padding: 2.5rem 2rem;
            max-width: 1200px;
        }

        /* === Sidebar === */
        section[data-testid="stSidebar"] > div {
            padding: 2rem 1.25rem;
        }
        section[data-testid="stSidebar"] hr {
            margin: 1.25rem 0;
        }

        /* === Cards === */
        .info-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 10px;
            padding: 1.5rem;
            margin-bottom: 1rem;
        }
        .info-card h3 {
            margin: 0 0 0.75rem 0;
            font-size: 1.1rem;
            font-weight: 600;
            color: #111827;
        }
        .info-card p, .info-card li {
            font-size: 0.9rem;
            color: #4b5563;
            line-height: 1.6;
        }
        .info-card ul {
            padding-left: 1.25rem;
            margin: 0.5rem 0 0 0;
        }
        .info-card li {
            margin-bottom: 0.3rem;
        }

        /* === Result Card (inside st.container border) === */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid #e5e7eb !important;
            border-radius: 10px !important;
            padding: 1.25rem !important;
            background: #ffffff !important;
        }

        /* === Result card icon + title === */
        .result-icon {
            font-size: 1.6rem;
            line-height: 1;
        }
        .result-card-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #111827;
            margin: 0;
        }
        .result-prediction {
            font-size: 0.9rem;
            color: #4b5563;
            margin: 0.5rem 0 0 0;
        }
        .result-prediction strong {
            color: #111827;
        }

        /* === Confidence badges === */
        .conf-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 500;
        }
        .conf-badge.high {
            background: #dcfce7;
            color: #166534;
        }
        .conf-badge.medium {
            background: #fef3c7;
            color: #92400e;
        }
        .conf-badge.low {
            background: #fee2e2;
            color: #991b1b;
        }

        /* === Progress bar === */
        .stProgress > div > div > div > div {
            background: #6366f1 !important;
            border-radius: 4px !important;
        }

        /* === Image border === */
        .image-container img {
            border: 1px solid #e5e7eb !important;
            border-radius: 10px !important;
        }

        /* === Grad-CAM cards === */
        .gradcam-card {
            border: 1px solid #e5e7eb;
            border-radius: 10px;
            padding: 1rem;
            background: #ffffff;
            text-align: center;
        }
        .gradcam-card p {
            font-size: 0.85rem;
            font-weight: 500;
            color: #374151;
            margin: 0 0 0.75rem 0;
        }
        .gradcam-card img {
            border-radius: 8px;
            border: 1px solid #f3f4f6;
        }

        /* === Sidebar styling === */
        .sidebar-section-title {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9ca3af;
            margin-bottom: 0.75rem;
        }

        /* === Analyse button === */
        div[data-testid="stButton"] button[kind="primary"] {
            background: #6366f1;
            border: none;
            color: white;
            font-size: 0.95rem;
            font-weight: 500;
            padding: 0.4rem 1.5rem;
            border-radius: 8px;
            height: 2.5rem;
            line-height: 1;
            box-shadow: none;
            transition: background 0.15s ease;
        }
        div[data-testid="stButton"] button[kind="primary"]:hover {
            background: #4f46e5;
            box-shadow: none;
            transform: none;
        }
        div[data-testid="stButton"] button[kind="primary"]:active {
            background: #4338ca;
        }

        /* === Spacing === */
        .section-spacer {
            margin: 1.5rem 0;
        }

        /* === File upload info === */
        .upload-info {
            font-size: 0.85rem;
            color: #4b5563;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Helpers (small UI utilities)
# ---------------------------------------------------------------------------

def _confidence_color(confidence: float) -> str:
    """Return a semantic color label based on confidence value."""
    if confidence >= 0.9:
        return "high"
    if confidence >= 0.7:
        return "medium"
    return "low"


def _render_result_card(
    title: str,
    label: str,
    confidence: float,
    icon: str,
) -> None:
    """Render a single prediction result inside a bordered container (card)."""
    with st.container(border=True):
        header_cols = st.columns([1, 6])
        with header_cols[0]:
            st.markdown(f"<span class='result-icon'>{icon}</span>", unsafe_allow_html=True)
        with header_cols[1]:
            st.markdown(
                f"<p class='result-card-title'>{title}</p>",
                unsafe_allow_html=True,
            )

        st.markdown(
            f"<p class='result-prediction'><strong>Prediction:</strong> {label}</p>",
            unsafe_allow_html=True,
        )

        # Semantic confidence display as a clean badge
        color_tag = _confidence_color(confidence)
        st.markdown(
            f"<p style='margin:0.4rem 0 0 0;'>"
            f"<span class='conf-badge {color_tag}'>Confidence: {confidence:.2%}</span>"
            f"</p>",
            unsafe_allow_html=True,
        )

        # Progress bar for fine-grained visual
        st.progress(min(confidence, 1.0))


def _render_gradcam_section(
    title: str,
    gradcam_image: np.ndarray | None,
    show_gradcam: bool,
) -> None:
    """Render a Grad-CAM image inside a clean card."""
    if not show_gradcam or gradcam_image is None:
        return
    st.markdown(
        f"<div class='gradcam-card'><p>{title}</p>",
        unsafe_allow_html=True,
    )
    st.image(
        gradcam_image,
        caption=None,
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached application
# ---------------------------------------------------------------------------

@st.cache_resource
def get_dashboard_app(run_gradcam: bool = True) -> DashboardApplication:
    """Initialize and cache the DashboardApplication.

    The DashboardApplication loads all module models (denomination,
    authenticity, quality) concurrently from configs/inference.yaml
    using the existing DeploymentInference layer.
    """
    return DashboardApplication(run_gradcam=run_gradcam)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Banknote Dashboard",
        layout="wide",
    )

    _load_css()

    # ---- Title section ----
    st.title("🏦 Banknote Analysis Dashboard")
    st.markdown(
        "Upload a banknote image to analyse denomination, authenticity "
        "and quality in one click."
    )
    st.divider()

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown(
            "<p class='sidebar-section-title'>Settings</p>",
            unsafe_allow_html=True,
        )

        show_gradcam = st.checkbox(
            "Show Grad-CAM visualisation",
            value=True,
            help="Generate Grad-CAM heatmaps for each prediction.",
        )

        st.divider()
        st.caption(
            "Models are configured in "
            "`configs/inference.yaml`."
        )
        st.markdown("---")
        st.caption("Banknote Authentication System")

    # ---- Upload section ----
    with st.container(border=True):
        uploaded_file = render_uploader()

    if uploaded_file is None:
        st.info("📤 Upload a banknote image to begin the analysis.")
        return

    image_pil = Image.open(uploaded_file).convert("RGB")

    # ---- Analyse button (prominent, centered) ----
    btn_cols = st.columns([1, 2, 1])
    with btn_cols[1]:
        analyse_clicked = st.button(
            "🚀 Analyse Banknote",
            type="primary",
            use_container_width=True,
        )

    # ---- Before analysis: show image preview once, beside a prompt ----
    if not analyse_clicked:
        preview_col, prompt_col = st.columns([1, 1], gap="large")
        with preview_col:
            st.image(
                image_pil,
                caption="Uploaded Banknote",
                use_container_width=True,
            )
        with prompt_col:
            st.markdown(
                "<div class='info-card'>"
                "<h3 style='margin-top:0;'>📋 Ready to Analyse</h3>"
                "<p>Your banknote image has been loaded. Click the "
                "<strong>🚀 Analyse Banknote</strong> button above to run "
                "the full AI analysis pipeline.</p>"
                "<p>The system will analyse:</p>"
                "<ul>"
                "<li><strong>💵 Denomination</strong> — Identify the note value</li>"
                "<li><strong>🔒 Authenticity</strong> — Detect forgery</li>"
                "<li><strong>📊 Quality</strong> — Assess physical condition</li>"
                "</ul>"
                "</div>",
                unsafe_allow_html=True,
            )
        return

    # ---- Run analysis ----
    try:
        with st.spinner("🔄 Running analysis across all modules …"):
            dashboard_app = get_dashboard_app(
                run_gradcam=show_gradcam,
            )

            # Convert PIL image to numpy array (RGB, H, W, 3, uint8)
            image_np = np.asarray(image_pil)

            # Run inference for all modules via the deployment layer
            result = dashboard_app.predict(image_np)

        st.success("✅ Analysis complete!")

        # ---- Side-by-side: image + results ----
        st.divider()
        left_col, right_col = st.columns([1, 1], gap="large")

        with left_col:
            st.image(
                image_pil,
                caption="Uploaded Banknote",
                use_container_width=True,
            )

        with right_col:
            _render_result_card(
                "Denomination",
                result.denomination.label,
                result.denomination.confidence,
                "💵",
            )

            _render_result_card(
                "Authenticity",
                result.authenticity.label,
                result.authenticity.confidence,
                "🔒",
            )

            _render_result_card(
                "Quality",
                result.quality.label,
                result.quality.confidence,
                "📊",
            )

        # ---- Grad-CAM section (below the side-by-side layout) ----
        if show_gradcam:
            st.divider()
            st.subheader("🔍 Grad-CAM Visualisations")

            gradcam_cols = st.columns(3, gap="medium")

            with gradcam_cols[0]:
                _render_gradcam_section(
                    "Denomination Grad-CAM",
                    result.denomination.gradcam,
                    show_gradcam,
                )

            with gradcam_cols[1]:
                _render_gradcam_section(
                    "Authenticity Grad-CAM",
                    result.authenticity.gradcam,
                    show_gradcam,
                )

            with gradcam_cols[2]:
                _render_gradcam_section(
                    "Quality Grad-CAM",
                    result.quality.gradcam,
                    show_gradcam,
                )

    except Exception as exc:
        st.exception(exc)


if __name__ == "__main__":
    main()
