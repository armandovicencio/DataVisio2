"""
Detection Utilities for YOLO11
"""

import numpy as np
from typing import List, Dict, Tuple
import cv2
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

class DetectionCounter:
    """Counter for tracking detections across frames"""

    def __init__(self):
        self.counts = defaultdict(int)
        self.total_detections = 0

    def update(self, class_names: List[str]):
        """Update counts with new detections"""
        for name in class_names:
            self.counts[name] += 1
            self.total_detections += 1

    def get_summary(self) -> Dict:
        """Get detection summary"""
        return {
            "total": self.total_detections,
            "by_class": dict(self.counts)
        }

    def reset(self):
        """Reset all counts"""
        self.counts.clear()
        self.total_detections = 0

def extract_detections(results) -> Dict:
    """Extract detection information from YOLO results"""
    info = {
        "boxes": [],
        "classes": [],
        "confidences": [],
        "class_names": []
    }

    try:
        if hasattr(results[0], 'boxes') and results[0].boxes is not None:
            boxes = results[0].boxes

            if boxes.xyxy is not None:
                info["boxes"] = boxes.xyxy.cpu().numpy().tolist()

            if boxes.cls is not None:
                info["classes"] = boxes.cls.cpu().numpy().astype(int).tolist()

            if boxes.conf is not None:
                info["confidences"] = boxes.conf.cpu().numpy().tolist()

            if hasattr(results[0], 'names'):
                names = results[0].names
                info["class_names"] = [names[cls] for cls in info["classes"]]

        info["count"] = len(info["boxes"])

    except Exception as e:
        logger.error(f"Error extracting detections: {e}")

    return info
