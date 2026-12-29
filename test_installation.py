import cv2
import numpy as np
import matplotlib
import pandas as pd
import torch
from ultralytics import YOLO

print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)

print("MPS available:", torch.backends.mps.is_available())

print("Everything installed successfully!")