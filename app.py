"""
DataVicio - YOLO11 Computer Vision Application
Main Streamlit Application
Version: 2.0
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
from ultralytics import YOLO
from typing import Tuple

st.set_page_config(
    page_title="DataVicio - YOLO11 Vision App",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        font-weight: bold;
        padding: 20px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🎯 DataVicio - YOLO11 Vision App</p>', unsafe_allow_html=True)

# Model Configuration
YOLO11_MODELS = {
    "Detection": {
        "YOLO11n (Nano)": "yolo11n.pt",
        "YOLO11s (Small)": "yolo11s.pt",
        "YOLO11m (Medium)": "yolo11m.pt",
        "YOLO11l (Large)": "yolo11l.pt",
        "YOLO11x (Extra Large)": "yolo11x.pt"
    },
    "Segmentation": {
        "YOLO11n-seg": "yolo11n-seg.pt",
        "YOLO11s-seg": "yolo11s-seg.pt",
        "YOLO11m-seg": "yolo11m-seg.pt",
        "YOLO11l-seg": "yolo11l-seg.pt",
        "YOLO11x-seg": "yolo11x-seg.pt"
    },
    "Pose Estimation": {
        "YOLO11n-pose": "yolo11n-pose.pt",
        "YOLO11s-pose": "yolo11s-pose.pt",
        "YOLO11m-pose": "yolo11m-pose.pt",
        "YOLO11l-pose": "yolo11l-pose.pt",
        "YOLO11x-pose": "yolo11x-pose.pt"
    },
    "Oriented Detection (OBB)": {
        "YOLO11n-obb": "yolo11n-obb.pt",
        "YOLO11s-obb": "yolo11s-obb.pt",
        "YOLO11m-obb": "yolo11m-obb.pt",
        "YOLO11l-obb": "yolo11l-obb.pt",
        "YOLO11x-obb": "yolo11x-obb.pt"
    },
    "Classification": {
        "YOLO11n-cls": "yolo11n-cls.pt",
        "YOLO11s-cls": "yolo11s-cls.pt",
        "YOLO11m-cls": "yolo11m-cls.pt",
        "YOLO11l-cls": "yolo11l-cls.pt",
        "YOLO11x-cls": "yolo11x-cls.pt"
    }
}

@st.cache_resource
def load_model(model_path: str):
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

st.sidebar.title("⚙️ Configuration")

task_type = st.sidebar.selectbox(
    "Select Task",
    list(YOLO11_MODELS.keys()),
    help="Choose the computer vision task"
)

model_name = st.sidebar.selectbox(
    "Select Model",
    list(YOLO11_MODELS[task_type].keys()),
    help="Choose model size"
)

model_path = YOLO11_MODELS[task_type][model_name]

with st.spinner(f"Loading {model_name}..."):
    model = load_model(model_path)

if model:
    st.sidebar.success(f"✅ {model_name} loaded!")
else:
    st.sidebar.error("❌ Failed to load model")
    st.stop()

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
iou_threshold = st.sidebar.slider("IOU Threshold", 0.0, 1.0, 0.45, 0.05)

source_type = st.sidebar.radio("Choose Input Source", ["Image", "Video", "Webcam"])

st.divider()

if source_type == "Image":
    st.subheader("📷 Image Detection")

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        image_np = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        if st.button("🚀 Run Detection"):
            with st.spinner("Processing..."):
                results = model.predict(source=image_np, conf=conf_threshold, iou=iou_threshold, verbose=False)
                annotated_image = results[0].plot()

                with col2:
                    st.subheader("Detection Results")
                    st.image(annotated_image, use_container_width=True)

                detections = len(results[0].boxes) if hasattr(results[0], 'boxes') else 0
                st.success(f"✅ Found {detections} objects")

elif source_type == "Video":
    st.subheader("🎥 Video Detection")
    st.info("Video processing feature - Upload a video file")

elif source_type == "Webcam":
    st.subheader("📹 Webcam Detection")
    st.info("Webcam feature - Real-time detection")

st.divider()
st.markdown("""
    <div style='text-align: center; color: #888; padding: 20px;'>
        <p>DataVicio - YOLO11 Computer Vision Application</p>
        <p>Powered by Ultralytics YOLO11 | Built with Streamlit</p>
    </div>
""", unsafe_allow_html=True)
