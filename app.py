"""Streamlit interface for particle image segmentation."""

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from analyzer.watershed import segment_particles


st.set_page_config(page_title="Particle Analyzer", layout="wide")
st.title("Real-Time Object & Particle Size Analyzer")
st.write("Upload a microscope image to preview it and run a basic watershed segmentation.")

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
if uploaded:
    image = np.asarray(Image.open(uploaded).convert("RGB"))
    left, right = st.columns(2)
    left.subheader("Original")
    left.image(image, use_container_width=True)
    if st.button("Run segmentation", type="primary"):
        try:
            labels, overlay = segment_particles(image)
            particle_count = len(np.unique(labels[labels > 1]))
            right.subheader("Watershed result")
            right.image(overlay, caption=f"Red lines mark watershed boundaries · {particle_count} regions", use_container_width=True)
            st.caption("Initial estimate only. Threshold polarity and watershed parameters may need adjustment for your images.")
        except (ValueError, cv2.error) as error:
            st.error(f"Could not segment this image: {error}")
else:
    st.info("Choose an image to begin.")
