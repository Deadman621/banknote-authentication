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

        if uploaded_file is not None:
            file_size_bytes = uploaded_file.size
            if file_size_bytes >= 1024 * 1024:
                file_size_str = f"{file_size_bytes / (1024 * 1024):.2f} MB"
            else:
                file_size_str = f"{file_size_bytes / 1024:.2f} KB"

            file_extension = uploaded_file.name.rsplit(".", 1)[-1].upper() if "." in uploaded_file.name else "Unknown"

            st.info(
                f"""
**Filename:** {uploaded_file.name}

**Size:** {file_size_str}

**Type:** {file_extension}
"""
            )

    with right_col:
        st.subheader("Image Preview")

        if uploaded_file is None:
            st.info("No image uploaded.")
        else:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Banknote", use_container_width=True)
            uploaded_file.seek(0)

    return uploaded_file
