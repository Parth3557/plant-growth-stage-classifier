import os

# Base directory for resolving model paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import torch.nn.functional as F
import timm
import numpy as np
from PIL import Image
import io

# ML Frameworks (PyTorch only at startup - TF lazy loaded)
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms

# TensorFlow will be lazy-imported when ResNet50V2 is selected
tf = None
keras = None
resnet_preprocess = None

app = Flask(__name__)
CORS(app)

# Global variables to track the currently loaded model
current_model_type = None
loaded_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# Pre-defined Class Names
CLASSES_EFFICIENTNET = ['flowering', 'fruiting', 'mature', 'seedling', 'vegetative']
CLASSES_VIT = ['seedling', 'vegetative', 'flowering', 'fruiting', 'mature']
CLASSES_RESNET = ['Germination', 'Vegetative', 'Flowering', 'Harvesting']

# Pre-defined Transforms
transform_efficientnet = A.Compose([
    A.Resize(height=224, width=224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

transform_vit = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def ensure_tensorflow():
    """Lazily imports TensorFlow only when needed."""
    global tf, keras, resnet_preprocess
    if tf is None:
        print("Importing TensorFlow (first-time)...")
        import tensorflow as _tf
        from tensorflow import keras as _keras
        from tensorflow.keras.applications.resnet_v2 import preprocess_input as _resnet_preprocess
        tf = _tf
        keras = _keras
        resnet_preprocess = _resnet_preprocess

        # Patch Dense layer to handle quantization_config from newer Keras versions
        _original_dense_init = _keras.layers.Dense.__init__
        def _patched_dense_init(self, *args, quantization_config=None, **kwargs):
            _original_dense_init(self, *args, **kwargs)
        _keras.layers.Dense.__init__ = _patched_dense_init
        print(f"TensorFlow {_tf.__version__} imported successfully (Dense layer patched).")

def unload_current_model():
    """Unloads the current model and frees memory before loading a new one."""
    global loaded_model, current_model_type
    
    if current_model_type is None:
        return
        
    print(f"Unloading model: {current_model_type}")
    
    if current_model_type in ["EfficientNet", "ViT"]:
        del loaded_model
        loaded_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    elif current_model_type == "ResNet50V2":
        del loaded_model
        loaded_model = None
        if tf is not None:
            tf.keras.backend.clear_session()
        
    current_model_type = None

def get_or_load_model(desired_model_type):
    """Loads the desired model if it is not already loaded."""
    global loaded_model, current_model_type
    
    if current_model_type == desired_model_type:
        return loaded_model
    
    unload_current_model()
    
    print(f"Loading model: {desired_model_type}")
    try:
        if desired_model_type == "EfficientNet":
            model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=5)
            model.load_state_dict(torch.load(os.path.join(BASE_DIR, "DL_Project", "best_plant_model.pth"), map_location=device))
            model = model.to(device)
            model.eval()
            loaded_model = model
            current_model_type = "EfficientNet"
            
        elif desired_model_type == "ViT":
            model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=5)
            model.load_state_dict(torch.load(os.path.join(BASE_DIR, "VIT", "best_vit_plant_model.pth"), map_location=device))
            model = model.to(device)
            model.eval()
            loaded_model = model
            current_model_type = "ViT"
            
        elif desired_model_type == "ResNet50V2":
            ensure_tensorflow()
            model = keras.models.load_model(os.path.join(BASE_DIR, "RESTNET50V2", "best_plant_model_new.keras"), compile=False)
            loaded_model = model
            current_model_type = "ResNet50V2"
            
        else:
            raise ValueError("Unknown model type requested.")
            
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None
        
    return loaded_model

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image part in the request"}), 400
        
    if 'model_type' not in request.form:
        return jsonify({"error": "No model_type specified (EfficientNet, ViT, or ResNet50V2)"}), 400
        
    file = request.files['image']
    model_type = request.form['model_type']
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if model_type not in ["EfficientNet", "ViT", "ResNet50V2"]:
        return jsonify({"error": "Invalid model type. Must be: EfficientNet, ViT, or ResNet50V2"}), 400
        
    try:
        # Load Image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Load the right model (unloading previous if necessary)
        model = get_or_load_model(model_type)
        if model is None:
            return jsonify({"error": f"Failed to load the model: {model_type}"}), 500

        # Run Inference Pipeline
        if model_type == "EfficientNet":
            img_array = np.array(image)
            tensor_img = transform_efficientnet(image=img_array)['image'].unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(tensor_img)
                probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
            
            top_idx = int(np.argmax(probabilities))
            class_names = CLASSES_EFFICIENTNET
            
        elif model_type == "ViT":
            tensor_img = transform_vit(image).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(tensor_img)
                probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
                
            top_idx = int(np.argmax(probabilities))
            class_names = CLASSES_VIT
            
        elif model_type == "ResNet50V2":
            ensure_tensorflow()
            img_resized = image.resize((224, 224))
            img_array = np.array(img_resized, dtype=np.float32)
            img_array = resnet_preprocess(img_array)
            img_batch = np.expand_dims(img_array, axis=0)
            
            preds = model.predict(img_batch, verbose=0)[0]
            probabilities = preds
            top_idx = int(np.argmax(probabilities))
            class_names = CLASSES_RESNET

        # Format Results
        top_prob = float(probabilities[top_idx])
        predicted_class = class_names[top_idx]
        
        breakdown = {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}
        
        return jsonify({
            "model_used": model_type,
            "predicted_class": predicted_class,
            "confidence": top_prob,
            "breakdown": breakdown
        }), 200

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    app.run(host='0.0.0.0', port=port, debug=False)
