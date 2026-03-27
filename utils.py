import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

def preprocess_image(image_bytes):
    # Convert bytes → PIL Image
    image = Image.open(image_bytes).convert("RGB")

    # Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    tensor = transform(image).unsqueeze(0)
    return tensor