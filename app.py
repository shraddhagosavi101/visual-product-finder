import streamlit as st
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from model import extract_features, classify_image
import tempfile

# Page config
st.set_page_config(page_title="Visual Product Finder", layout="centered")

st.markdown(
    """
    <style>
    body {
        background-color: #f5f5f5;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load data
features = pickle.load(open("features.pkl", "rb"))
paths = pickle.load(open("paths.pkl", "rb"))

# Title
st.markdown("<h1 style='text-align: center;'>🛍️ Visual Product Finder</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image to find similar products</p>", unsafe_allow_html=True)

st.write("---")

# Upload section
uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())

    st.markdown("## 📸 Your Image")
    st.image(uploaded_file, width=350)
    st.caption("Analyzing visual features...")

    # Extract features
    with st.spinner("🔍 Analyzing image..."):
        query_features = extract_features(temp_file.name)
        label, confidence = classify_image(temp_file.name)

    st.markdown("### 🧠 Prediction")
    label = label.replace("_", " ").title()
    st.success(f"Detected: {label} ({confidence*100:.2f}% confidence)")

    # Similarity
    similarity = cosine_similarity([query_features], features)[0]
    top_indices = similarity.argsort()[-3:][::-1]

    st.write("---")
    st.markdown("## 🔍 Similar Products")
    st.caption("Top matches based on visual similarity")

    # Display in columns
    cols = st.columns(3)

    for idx, i in enumerate(top_indices):
        with cols[idx]:
            st.markdown(
                """
                <div style='padding:10px; border-radius:10px; background-color:#1e1e1e'>
                """,
                unsafe_allow_html=True
            )
            st.image(paths[i], use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    st.write("---")
    st.markdown(
    "<p style='text-align:center; color:gray;'>Built with ❤️ by <b>Shraddha Gosavi</b> using AI & Streamlit</p>",
    unsafe_allow_html=True
    )