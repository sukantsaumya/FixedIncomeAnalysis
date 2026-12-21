"""Entry point: one app, a page per market."""

import sys
from pathlib import Path

# Make `src` and `lab` importable however the app is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

st.set_page_config(page_title="Fixed income research", layout="wide")

st.navigation(
    [
        st.Page("views/us_treasury.py", title="US Treasuries", icon="🇺🇸", default=True),
        st.Page("views/india.py", title="India: bonds & gold", icon="🇮🇳"),
    ]
).run()
