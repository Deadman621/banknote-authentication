from __future__ import annotations

import streamlit as st
import numpy as np
from PIL import Image

from src.application.dashboard import DashboardApplication
from src.dashboard.components.uploader import render_uploader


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
        cols = st.columns([1, 2])
        with cols[0]:
            st.markdown(f"### {icon}")
        with cols[1]:
            st.markdown(f"#### {title}")

        st.markdown(f"**Prediction:** {label}")

        # Semantic confidence display
        color_tag = _confidence_color(confidence)
        if color_tag == "high":
            st.success(f"Confidence: **{confidence:.2%}**")
        elif color_tag == "medium":
            st.warning(f"Confidence: **{confidence:.2%}**")
        else:
            st.error(f"Confidence: **{confidence:.2%}**")

        # Progress bar for fine-grained visual
        st.progress(min(confidence, 1.0))


def _render_gradcam_section(
    title: str,
    gradcam_image: np.ndarray | None,
    show_gradcam: bool,
) -> None:
    """Render a Grad-CAM image inside a bordered container."""
    if not show_gradcam or gradcam_image is None:
        return
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.image(
            gradcam_image,
            caption=title,
            use_container_width=True,
        )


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

    st.title("🏦 Banknote Analysis Dashboard")
    st.markdown(
        "Upload a banknote image to analyse denomination, authenticity "
        "and quality in one click."
    )

    # Spacer
    st.divider()

    # ---- Sidebar ----
    with st.sidebar:
        st.header("⚙️ Settings")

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

    # ---- Upload section ----
    uploaded_file = render_uploader()

    if uploaded_file is None:
        st.info("📤 Upload a banknote image to begin the analysis.")
        return

    image_pil = Image.open(uploaded_file).convert("RGB")

    # ---- Analyse button ----
    if not st.button("🔍 Analyse", type="primary", use_container_width=True):
        # Show the uploaded image while waiting for the user to click Analyse
        st.image(
            image_pil,
            caption="Uploaded banknote — click **Analyse** to run the full pipeline.",
            use_container_width=True,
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

        st.divider()

        # ---- Side-by-side: image + results ----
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
