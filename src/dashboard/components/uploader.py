"""File uploader component for the dashboard."""

import streamlit as st


def render_uploader():
    """Display the file uploader section, then return the uploaded file."""
    st.subheader("📤 Upload Banknote Image")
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

        file_extension = (
            uploaded_file.name.rsplit(".", 1)[-1].upper()
            if "." in uploaded_file.name
            else "Unknown"
        )

        st.info(
            f"""
**Filename:** {uploaded_file.name}

**Size:** {file_size_str}

**Type:** {file_extension}
"""
        )

    return uploaded_file
