"""Streamlit web app: predict the clothing department from a customer review."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from text_utils import clean_text

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="Review Department Classifier", page_icon="🛍️", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    model = joblib.load(MODEL_DIR / "model.joblib")
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    return model, vectorizer, meta


model, vectorizer, meta = load_artifacts()

EXAMPLES = {
    "Dress": "Beautiful floral maxi dress, perfect for a summer wedding. The skirt flows nicely and I got lots of compliments.",
    "Jeans": "These jeans fit great in the waist but the legs are a bit long. Love the dark wash, very flattering.",
    "Top": "Soft cotton tee with a relaxed fit. I bought it in two colors and wear it with everything.",
    "Jacket": "This blazer looks sharp and the lining is lovely. Runs slightly small in the shoulders, so size up.",
    "Intimates": "Super soft bralette, so comfortable I wear it every day. Great support and no digging straps.",
}
EMOJI = {"Tops": "👚", "Dresses": "👗", "Bottoms": "👖", "Intimate": "🩱", "Jackets": "🧥", "Trend": "✨"}

if "review" not in st.session_state:
    st.session_state.review = ""


def set_example(text):
    st.session_state.review = text


# ---------- Sidebar ----------
with st.sidebar:
    st.header("About the model")
    st.write(f"**Algorithm:** {meta['best_model']} (probability-calibrated)")
    st.write("**Features:** TF-IDF, unigrams + bigrams")
    st.write("**Training data:** Women's E-Commerce Clothing Reviews")
    m = meta["metrics"]
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['Accuracy']:.1%}")
    c2.metric("Macro F1", f"{m['F1 (macro)']:.2f}")
    st.caption("Per-class F1 on the test set")
    st.dataframe(pd.Series(meta["per_class_f1"], name="F1").to_frame().style.format("{:.2f}"),
                 width="stretch")
    st.caption("*Trend* has very few training reviews, so the model rarely predicts it.")
    st.markdown(f"[Dataset source]({meta['dataset_url']})")

# ---------- Main ----------
st.title("🛍️ Review → Department Classifier")
st.write("Paste a customer review of a women's clothing item. The model predicts which "
         "store department the product belongs to.")

st.caption("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(text,), width="stretch")

review = st.text_area("Customer review", key="review", height=150,
                      placeholder="e.g. I love this dress, the fabric is soft and it fits perfectly...")

if st.button("Predict department", type="primary"):
    cleaned = clean_text(review)
    if not review.strip():
        st.warning("Please enter a review first.")
    elif not cleaned:
        st.warning("That text has no usable words after cleaning. Try a longer, more descriptive review.")
    else:
        proba = model.predict_proba(vectorizer.transform([cleaned]))[0]
        probs = pd.Series(proba, index=model.classes_).sort_values(ascending=False)
        top, conf = probs.index[0], probs.iloc[0]

        st.success(f"### {EMOJI.get(top, '')} Predicted department: **{top}**")
        st.metric("Confidence", f"{conf:.1%}")
        if conf < 0.5:
            st.info("Low confidence: the review doesn't clearly point to one department "
                    "(for example, it never names the item).")
        if len(cleaned.split()) < 3:
            st.info("Very short reviews give the model little to work with.")

        st.subheader("Probability for each department")
        st.bar_chart(probs, horizontal=True)
        st.dataframe(probs.rename("probability").to_frame().style.format("{:.1%}"),
                     width="stretch")

        with st.expander("See the preprocessed text the model received"):
            st.code(cleaned)
