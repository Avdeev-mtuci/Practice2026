import torch
import torch.nn as nn
import timm
import gradio as gr
from torchvision import transforms
from PIL import Image

MODEL_PATH = "convnext_tiny.pth"
CLASS_NAMES = [
    "Однолетние культуры","Лес","Растительность",
    "Автомагистраль","Промышленная зона","Пастбище",
    "Многолетние культуры","Жилая застройка","Река","Море/Озеро"
]

INPUT_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class CustomHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)

model = timm.create_model("convnext_tiny", pretrained=False, num_classes=0)

model.head = CustomHead(model.num_features, len(CLASS_NAMES))

print(f"Device: {DEVICE}")

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict(image: Image.Image) -> dict:
    img_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

def classify_with_label(image: Image.Image) -> str:
    probs = predict(image)
    best_class = max(probs, key=probs.get)
    return f"{best_class} ({probs[best_class]:.2%})"

iface = gr.Interface(
    fn=classify_with_label,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Классификация территории по спутниковому снимку",
    description="Загрузите спутниковый снимок. Модель определит тип землепользования.",
    examples = [
        "examples/Screenshot_1.png","examples/Screenshot_2.png",
        "examples/Screenshot_3.png","examples/Screenshot_4.png",
        "examples/Screenshot_5.png","examples/Screenshot_6.png"
    ]
)

if __name__ == "__main__":
    iface.launch(share=False)