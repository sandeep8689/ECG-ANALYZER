import torch
import torch.nn as nn
from torchvision import models

class ECGModel:
    def __init__(self):
        self.device = torch.device("cpu")

        # EfficientNet base
        self.model = models.efficientnet_b0(pretrained=True)

        # Change output to 5 ECG classes
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, 5)

        # 🔥 LOAD TRAINED WEIGHTS
        try:
            self.model.load_state_dict(
                torch.load("ecg_model.pth", map_location=self.device)
            )
            print("✅ ECG trained weights loaded")
        except:
            print("⚠️ No trained weights found, using default")

        self.model.eval()
        self.model.to(self.device)

    def predict(self, image_tensor):
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(image_tensor)
            probs = torch.softmax(output, dim=1)

            confidence, predicted = torch.max(probs, 1)

            return predicted.item(), confidence.item()


LABELS = [
    "Normal",
    "Atrial Fibrillation",
    "Ventricular Tachycardia",
    "Bradycardia",
    "Other Abnormality"
]