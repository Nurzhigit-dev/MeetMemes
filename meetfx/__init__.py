"""MeetFX: hand-gesture memes and a vanishing act for video calls."""
import os

# These must be set before OpenCV / MediaPipe are first imported.
os.environ.setdefault("GLOG_minloglevel", "2")          # quiet MediaPipe's startup chatter
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # webcam opens in ~1s instead of ~5s

__version__ = "1.1.0"
