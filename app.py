"""The app: measure the particles in a photo, a video, or the picture of a live camera.

    streamlit run app.py

Streamlit runs this whole file again, from top to bottom, every time somebody changes something on
the page. Slow steps are therefore cached, and what must survive (the particles counted in a video
so far) is kept in st.session_state. The pages themselves are in the ui/ folder.
"""

import streamlit as st

from ui.photo_page import photo_page
from ui.video_page import camera_page, video_page

PAGES = {"Photo": photo_page, "Video": video_page, "Live camera": camera_page}


def main() -> None:
    st.set_page_config(page_title="Particle Size Analyzer", page_icon="🧪", layout="wide")
    st.title("Particle Size Analyzer")
    PAGES[st.sidebar.radio("What to measure", PAGES, horizontal=True)]()


main()
