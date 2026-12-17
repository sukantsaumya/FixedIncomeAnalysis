"""Entry point: one app, a page per market."""

import streamlit as st

st.set_page_config(page_title="Fixed Income Analysis", layout="wide")

st.navigation(
    [
        st.Page("views/us_treasury.py", title="US Treasuries", icon="🇺🇸", default=True),
        st.Page("views/india.py", title="India: bonds & gold", icon="🇮🇳"),
    ]
).run()
