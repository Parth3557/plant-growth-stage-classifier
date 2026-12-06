import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
import timm
from PIL import Image

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="ViT Plant Identifier", page_icon="🌿")
st.title("🌿 Vision Transformer: Plant Stage AI")
st.write("Upload an image to detect if the plant is a seedling, vegetative, flowering, fruiting, or mature.")

# --- 2. LOAD MODEL (Cached) ---
CLASS_NAMES = ["seedling", "vegetative", "flowering", "fruiting", "mature"]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@st.cache_resource
def load_model():
    # Load ViT-Base matching our training script
    model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=5)
    
    # map_location ensures it works on your laptop even if you don't have a GPU!
    model.load_state_dict(torch.load("best_vit_plant_model.pth", map_location=device))
    model = model.to(device)
    model.eval()
    return model

model = load_model()

# --- 3. PREPROCESSING ---
# This MUST match the val_transform from your Colab training script perfectly
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- 4. WEB UI & INFERENCE ---
uploaded_file = st.file_uploader("Choose a plant image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display Image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with st.spinner("Vision Transformer is analyzing..."):
        # Preprocess
        tensor_img = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(tensor_img)
            probabilities = F.softmax(outputs, dim=1)[0]
            
        # Get top result
        top_prob, top_class_idx = torch.max(probabilities, dim=0)
        predicted_class = CLASS_NAMES[top_class_idx.item()]
        
        # Show Result
        st.success(f"### Prediction: **{predicted_class.upper()}**")
        st.info(f"**Confidence:** {top_prob.item() * 100:.2f}%")
        
        # Show all probabilities
        st.write("---")
        st.write("#### Probability Breakdown:")
        for i, class_name in enumerate(CLASS_NAMES):
            prob_percent = probabilities[i].item() * 100
            st.progress(probabilities[i].item(), text=f"{class_name.capitalize()}: {prob_percent:.2f}%")