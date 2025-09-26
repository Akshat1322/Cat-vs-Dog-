import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# 1. Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225))
])

# 2. Load model
vgg16 = models.vgg16(pretrained=False)
vgg16.classifier = nn.Sequential(
    nn.Linear(25088, 4096),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(4096, 1024),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(1024, 2)
)

checkpoint = torch.load("../vgg16.pth", map_location=torch.device("cpu"))
vgg16.load_state_dict(checkpoint)
vgg16.eval()

# 3. Streamlit UI
st.title("Cat vs Dog Classifier")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_tensor = transform(img).unsqueeze(0)

    # Prediction
    with torch.no_grad():
        output = vgg16(img_tensor)
        _, predicted = torch.max(output, 1)

    label = "Cat" if predicted.item() == 0 else "Dog"
    st.success(f"Prediction: **{label}**")
