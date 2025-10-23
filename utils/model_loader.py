"""
Model Loader Utilities for YOLO11
"""

from ultralytics import YOLO
import streamlit as st
from pathlib import Path
from typing import Optional, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelManager:
    """Manages YOLO11 model loading and caching"""

    def __init__(self):
        self.models_cache: Dict[str, YOLO] = {}

    @staticmethod
    @st.cache_resource
    def load_model(model_name: str, _model_path: Optional[str] = None) -> Optional[YOLO]:
        """Load YOLO11 model with caching"""
        try:
            if _model_path and Path(_model_path).exists():
                logger.info(f"Loading custom model from {_model_path}")
                model = YOLO(_model_path)
            else:
                logger.info(f"Loading pretrained model: {model_name}")
                model = YOLO(model_name)

            logger.info(f"Model {model_name} loaded successfully")
            return model

        except Exception as e:
            logger.error(f"Error loading model {model_name}: {e}")
            return None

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
