"""Run from the project root with python code/demo.py."""
from html import escape
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import DEFAULT, load, predict

st.set_page_config(page_title="Arabizi to Egyptian Arabic", page_icon="🇪🇬", layout="centered")


@st.cache_resource(show_spinner="Loading the Egyptian Arabic model…")
def get_engine(modified):
    # Small inputs run comfortably on CPU, even during GPU training.
    return load(DEFAULT, device="cpu")


def set_example(example):
    st.session_state.sentence = example


examples = {
    "University": "ana 3ayez aroo7 el gam3a bokra",
    "Greeting": "enta 3amel eh?",
    "Meeting": "3andy meeting el sa3a 7",
}
st.session_state.setdefault("sentence", examples["University"])
st.caption("TEAM 17   /   EGYPTIAN ARABIC")
st.title("From Arabizi to Arabic")
st.write("Type Egyptian Arabic in Latin letters and digits to see it in Arabic script.")
with st.container(horizontal=True, gap="small"):
    for label, sentence in examples.items():
        st.button(label, on_click=set_example, args=(sentence,))
text = st.text_area("Egyptian Arabizi", key="sentence", max_chars=600, height=100)
if st.button("Transliterate", type="primary", icon=":material/translate:"):
    if not text.strip():
        st.warning("Enter an Arabizi sentence first.")
    elif not DEFAULT.is_file():
        st.error("The checkpoint is missing. Restore models/best_model.pt in the project folder.")
    else:
        try:
            with st.spinner("Writing in Arabic…"):
                engine = get_engine(DEFAULT.stat().st_mtime_ns)
                st.session_state.output = (text, predict(engine, [text])[0])
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"Could not convert this sentence. {exc}")

source, result = st.session_state.get("output", (None, None))
if source == text and result:
    with st.container(border=True):
        st.caption("Egyptian Arabic   /   مصري")
        st.html(f'<h2 lang="ar" dir="rtl">{escape(result)}</h2>')
        with st.expander("Copy as plain text"):
            st.code(result, language=None, wrap_lines=True)

st.divider()
st.caption("Character CNN Transformer  ·  Local inference  ·  Your text stays on this computer.")
