"""File uploader component for the dashboard."""

import streamlit as st
from PIL import Image


def render_uploader():
    """Display the file uploader section and image preview, then return the uploaded file."""
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Step 1: Upload Banknote Image")
        st.write("Upload a banknote image to begin AI analysis.")

        uploaded_file = st.file_uploader(
            "Choose a banknote image",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
        )

    with right_col:
        st.subheader("Image Preview")

        if uploaded_file is None:
            st.info("No image uploaded.")
        else:
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
            uploaded_file.seek(0)

    return uploaded_file
