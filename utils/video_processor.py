"""
Video Processing Utilities for YOLO11
"""

import cv2
import numpy as np
from typing import Generator, Tuple, Optional
import tempfile
import logging

logger = logging.getLogger(__name__)

class VideoProcessor:
    """Handles video processing operations"""

    def __init__(self, video_source):
        self.video_source = video_source
        self.cap = None
        self.frame_count = 0

    def __enter__(self):
        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {self.video_source}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cap:
            self.cap.release()

    def get_properties(self) -> dict:
        """Get video properties"""
        return {
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": int(self.cap.get(cv2.CAP_PROP_FPS)),
            "total_frames": int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        }

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read next frame from video"""
        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
        return ret, frame

class VideoWriter:
    """Handles video writing operations"""

    def __init__(self, output_path: str, fps: int, width: int, height: int, fourcc: str = 'mp4v'):
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self.fourcc = cv2.VideoWriter_fourcc(*fourcc)
        self.writer = None

    def __enter__(self):
        self.writer = cv2.VideoWriter(self.output_path, self.fourcc, self.fps, (self.width, self.height))
        if not self.writer.isOpened():
            raise ValueError(f"Cannot create video writer: {self.output_path}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.writer:
            self.writer.release()

    def write_frame(self, frame: np.ndarray):
        """Write frame to video"""
        self.writer.write(frame)
