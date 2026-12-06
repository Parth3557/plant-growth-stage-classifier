import streamlit as st
import torch
import timm
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import torch.nn.functional as F

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Plant Stage AI", page_icon="🌱")
st.title("🌱 Smart Plant Growth Stage Identifier")
st.write("Upload an image of a pomegranate plant to detect if it is a seedling, vegetative, flowering, fruiting, or mature.")

# --- 2. LOAD MODEL (Cached for speed) ---
class_names = ['flowering', 'fruiting', 'mature', 'seedling', 'vegetative']
device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_model():
    # Note: pretrained=False because we are loading our own trained weights!
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=5)
    
    # map_location ensures it works even if the server doesn't have a GPU
    model.load_state_dict(torch.load("best_plant_model.pth", map_location=device))
    model = model.to(device)
    model.eval()
    return model

model = load_model()

# --- 3. IMAGE PREPROCESSING ---
transform = A.Compose([
    # FIX: Explicitly stating height and width for your local Windows version
    A.Resize(height=224, width=224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# --- 4. WEB UI & INFERENCE ---
uploaded_file = st.file_uploader("Choose a plant image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with st.spinner("Analyzing plant features..."):
        # Process the image
        img_array = np.array(image)
        tensor_img = transform(image=img_array)['image'].unsqueeze(0).to(device)
        
        # Run through the model
        with torch.no_grad():
            outputs = model(tensor_img)
            probabilities = F.softmax(outputs, dim=1)[0]
            
        # Get results
        top_prob, top_class_idx = torch.max(probabilities, dim=0)
        predicted_class = class_names[top_class_idx.item()]
        
        # Display Results
        st.success(f"### Predicted Stage: **{predicted_class.upper()}**")
        st.info(f"**Confidence:** {top_prob.item() * 100:.2f}%")
        
        # Show breakdown of all probabilities
        st.write("#### Probability Breakdown:")
        for i, class_name in enumerate(class_names):
            st.progress(float(probabilities[i].item()), text=f"{class_name.capitalize()}: {probabilities[i].item() * 100:.2f}%")