# ─── CELL 1: SETUP ────────────────────────────────────────────────────────
!pip install -q roboflow



# ─── CELL 2: IMPORTS & GPU ────────────────────────────────────────────────
import os, shutil, random, yaml
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.applications.resnet_v2 import preprocess_input
from sklearn.utils.class_weight import compute_class_weight

# Force GPU usage and Mixed Precision for faster training
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    keras.mixed_precision.set_global_policy('mixed_float16')
    print(f"GPU Configured: {gpus}")
else:
    print("NO GPU FOUND! Go to Runtime -> Change runtime type -> Select T4 GPU.")



# ─── CELL 3: CONFIGURATION (COLAB PATHS) ──────────────────────────────────
RAW_DIR     = Path('/content/raw_datasets')
MERGED_DIR  = Path('/content/merged_dataset')
SPLIT_DIR   = Path('/content/split_dataset')

IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS_HEAD = 15
EPOCHS_FINE = 30
LR_HEAD     = 1e-3
LR_FINE     = 1e-5

UNIFIED_CLASSES = ['Germination', 'Vegetative', 'Flowering', 'Harvesting']



# ─── CELL 4: ROBOFLOW DOWNLOAD (COLAB SECRETS) ──────────────────────────
from roboflow import Roboflow
from google.colab import userdata

# Make sure you add 'ROBOFLOW_API_KEY' to the Secrets (key icon) on the left sidebar
RF_API_KEY = userdata.get('ROBOFLOW_API_KEY')
rf = Roboflow(api_key=RF_API_KEY)

# (Add your Roboflow download logic from Section 2 of your original notebook here)



DATASETS = [
    {
        'name'      : 'plant-growth-stage-detection',
        'workspace' : 'mendozajrl',
        'project'   : 'plant-growth-stage-detection',
        'version'   : 1,
        'format'    : 'yolov8',
    },
    {
        'name'      : 'plant-growth-stage-detection-ver2',
        'workspace' : 'wwwilson',
        'project'   : 'plant-growth-stage-detection-ver2',
        'version'   : 1,
        'format'    : 'yolov8',
    },
    {
        'name'      : 'bean-plant-growth-stage-dataset',
        'workspace' : 'mendozajrl',
        'project'   : 'bean-plant-growth-stage-dataset',
        'version'   : 1,
        'format'    : 'yolov8',
    },
    {
        'name'      : 'general-plant-growth-stage-model',
        'workspace' : 'general-plant-growth-stage-detection-model',
        'project'   : 'general-plant-growth-stage-model',
        'version'   : 1,
        'format'    : 'yolov8',
    },
]

RAW_DIR.mkdir(parents=True, exist_ok=True)

downloaded_paths = []

for ds in DATASETS:
    dest = RAW_DIR / ds['name']
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n⬇  Downloading: {ds['name']} (format={ds['format']}) ...")
    try:
        project = rf.workspace(ds['workspace']).project(ds['project'])
        dataset = project.version(ds['version']).download(
            ds['format'], location=str(dest), overwrite=True
        )
        downloaded_paths.append(dest)
        print(f"   ✔ Saved to {dest}")
    except Exception as e:
        print(f"   ✘ Failed ({e}) — skipping.")

print(f"\nSuccessfully downloaded {len(downloaded_paths)} / {len(DATASETS)} datasets.")
print("\nNext step: Section 3 will parse YOLOv8 labels and crop bounding boxes → class images.")

import yaml

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
CROP_PADDING = 0.05   # add 5% padding around each bounding box crop


# ── Helper: read data.yaml and return {class_id: class_name} ─────────────────
def load_class_map(dataset_root: Path) -> dict:
    """
    Parse the data.yaml that Roboflow includes in every YOLOv8 download.
    Returns a dict mapping integer class_id → raw class name string.
    """
    yaml_path = dataset_root / 'data.yaml'
    if not yaml_path.exists():
        # Fallback: search one level deeper
        hits = list(dataset_root.rglob('data.yaml'))
        if not hits:
            raise FileNotFoundError(f'data.yaml not found under {dataset_root}')
        yaml_path = hits[0]
    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    # 'names' is either a list or a dict {id: name}
    names = meta.get('names', [])
    if isinstance(names, list):
        return {i: n for i, n in enumerate(names)}
    return {int(k): v for k, v in names.items()}


def map_label(raw_label: str):
    """Map a raw dataset class name → unified taxonomy label. Returns None if unmappable."""
    key = raw_label.lower().replace('-', ' ').replace('_', ' ').strip()
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    for pattern, unified in LABEL_MAP.items():
        if pattern in key or key in pattern:
            return unified
    return None


def yolo_to_pixel(cx, cy, w, h, img_w, img_h):
    """
    Convert YOLOv8 normalised box (cx, cy, w, h) to pixel coordinates.
    Returns (x1, y1, x2, y2) — top-left and bottom-right corners.
    """
    cx_px = cx * img_w
    cy_px = cy * img_h
    w_px  = w  * img_w
    h_px  = h  * img_h

    # Add padding
    pad_x = w_px * CROP_PADDING
    pad_y = h_px * CROP_PADDING

    x1 = max(0,     int(cx_px - w_px / 2 - pad_x))
    y1 = max(0,     int(cy_px - h_px / 2 - pad_y))
    x2 = min(img_w, int(cx_px + w_px / 2 + pad_x))
    y2 = min(img_h, int(cy_px + h_px / 2 + pad_y))
    return x1, y1, x2, y2


def extract_crops_from_dataset(ds_root: Path, merged_dir: Path, ds_name: str):
    """
    Walk a YOLOv8 dataset directory, crop each bounding box from its source
    image, map the class to the unified taxonomy, and save the crop.

    Expected layout under ds_root:
        {train,valid,test}/images/*.jpg
        {train,valid,test}/labels/*.txt

    Returns (total_crops_saved, total_skipped)
    """
    try:
        class_map = load_class_map(ds_root)
    except FileNotFoundError as e:
        print(f'  ✘ {e}')
        return 0, 0

    print(f'  Classes in data.yaml: {class_map}')

    saved  = 0
    skipped = 0

    # Iterate train / valid / test splits
    for split_dir in ds_root.iterdir():
        if not split_dir.is_dir() or split_dir.name not in ('train', 'valid', 'test'):
            continue

        img_dir   = split_dir / 'images'
        label_dir = split_dir / 'labels'

        if not img_dir.exists() or not label_dir.exists():
            # Some datasets use flat structure — try the split dir itself
            img_dir   = split_dir
            label_dir = split_dir

        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            label_path = label_dir / (img_path.stem + '.txt')
            if not label_path.exists():
                skipped += 1
                continue

            try:
                img = Image.open(img_path).convert('RGB')
            except Exception:
                skipped += 1
                continue

            img_w, img_h = img.size

            with open(label_path) as f:
                lines = [l.strip() for l in f if l.strip()]

            for idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue

                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])

                raw_label = class_map.get(class_id, f'class_{class_id}')
                unified   = map_label(raw_label)

                if unified is None:
                    skipped += 1
                    continue

                x1, y1, x2, y2 = yolo_to_pixel(cx, cy, w, h, img_w, img_h)

                # Skip degenerate boxes
                if (x2 - x1) < 10 or (y2 - y1) < 10:
                    skipped += 1
                    continue

                crop = img.crop((x1, y1, x2, y2))

                # Unique filename: <dataset>__<split>__<stem>__<idx>.jpg
                out_name = f"{ds_name}__{split_dir.name}__{img_path.stem}__{idx:03d}.jpg"
                out_path = merged_dir / unified / out_name

                if not out_path.exists():
                    crop.save(out_path, 'JPEG', quality=95)
                saved += 1

    return saved, skipped


# ── Create unified class directories ─────────────────────────────────────────
for cls in UNIFIED_CLASSES:
    (MERGED_DIR / cls).mkdir(parents=True, exist_ok=True)

total_saved   = 0
total_skipped = 0

for ds_path in sorted(RAW_DIR.iterdir()):
    if not ds_path.is_dir():
        continue
    print(f"\nExtracting crops: {ds_path.name}")
    s, sk = extract_crops_from_dataset(ds_path, MERGED_DIR, ds_path.name)
    print(f"  ✔ Saved {s} crops   (skipped {sk})")
    total_saved   += s
    total_skipped += sk

print(f"\n{'='*45}")
print(f"  Total crops saved   : {total_saved}")
print(f"  Total skipped       : {total_skipped}")
print(f"{'='*45}")

# 1. Define your Label Map
LABEL_MAP = {
    'germination': 'Germination',
    'sprout': 'Germination',
    'vegetative': 'Vegetative',
    'flowering': 'Flowering',
    'harvesting': 'Harvesting'
}

# 2. Paste ALL the crop extraction code you just shared here:
import yaml
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
CROP_PADDING = 0.05
# ... (rest of your provided code) ...
# print(f"  Total skipped        : {total_skipped}")

# 3. Add the split-folders logic at the very end
!pip install -q split-folders
import splitfolders

print("\nSplitting merged dataset into Train (80%), Val (10%), Test (10%)...")
splitfolders.ratio(
    MERGED_DIR,
    output=SPLIT_DIR,
    seed=42,
    ratio=(0.8, 0.1, 0.1),
    group_prefix=None
)
print("Splitting complete! You are now ready to run CELL 5.")

# ─── CELL 5: DATA PIPELINE & CLASS IMBALANCE HANDLING ───────────────────
def build_dataset(split):
    return keras.utils.image_dataset_from_directory(
        SPLIT_DIR / split,
        labels='inferred',
        label_mode='categorical',
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=(split == 'train')
    )

train_ds = build_dataset('train')
val_ds   = build_dataset('val')
test_ds  = build_dataset('test')

# Compute class weights for imbalance
train_labels = []
for images, labels in train_ds.unbatch():
    train_labels.append(np.argmax(labels.numpy()))

class_weights_arr = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
CLASS_WEIGHTS = dict(enumerate(class_weights_arr))
print(f"Computed Class Weights: {CLASS_WEIGHTS}")

train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)
val_ds   = val_ds.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)
test_ds  = test_ds.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)



# ─── CELL 6: MODEL BUILDING (RESNET50V2 & NOISE FIX) ────────────────────
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.1),
    layers.GaussianNoise(0.01)
], name="data_augmentation")

base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
base_model.trainable = False

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(len(UNIFIED_CLASSES), activation='softmax', dtype='float32')(x)

model = keras.Model(inputs, outputs)
model.compile(optimizer=keras.optimizers.Adam(LR_HEAD), loss='categorical_crossentropy', metrics=['accuracy'])



# ─── CELL 7: PHASE 1 TRAINING ─────────────────────────────────────────────
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    class_weight=CLASS_WEIGHTS
)



# ─── CELL 8: PHASE 2 FINE-TUNING (UNFREEZE TOP 50) ────────────────────────
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(LR_FINE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    class_weight=CLASS_WEIGHTS,
    callbacks=[callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
)

loss, accuracy = model.evaluate(test_ds)
print(f"Final Test Accuracy: {accuracy * 100:.2f}%")

# ─── VISUALIZATION IMPORTS ────────────────────────────────────────────────
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# Set general plotting style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ─── DATASET DISTRIBUTION CHARTS ──────────────────────────────────────────
def plot_distributions():
    splits = ['train', 'val', 'test']
    split_counts = {split: [] for split in splits}
    class_totals = {cls: 0 for cls in UNIFIED_CLASSES}

    # Count files
    for split in splits:
        for cls in UNIFIED_CLASSES:
            path = SPLIT_DIR / split / cls
            count = len(list(path.glob('*.jpg'))) if path.exists() else 0
            split_counts[split].append(count)
            class_totals[cls] += count

    # 1. Class Distribution (Merged)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=list(class_totals.keys()), y=list(class_totals.values()), palette='viridis')
    plt.title('Overall Class Distribution (Merged Dataset)')
    plt.ylabel('Number of Images')
    plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 2. Split Distribution
    fig, ax = plt.subplots(figsize=(12, 6))
    bottom = np.zeros(len(UNIFIED_CLASSES))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for i, split in enumerate(splits):
        ax.bar(UNIFIED_CLASSES, split_counts[split], label=split.capitalize(), bottom=bottom, color=colors[i])
        bottom += np.array(split_counts[split])

    plt.title('Train / Val / Test Split Distribution')
    plt.ylabel('Number of Images')
    plt.legend()
    plt.savefig('split_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_distributions()

# ─── AUGMENTATION & NOISE COMPARISON ──────────────────────────────────────
def plot_augmentations(dataset, aug_layer):
    # Get a single batch
    for images, labels in dataset.take(1):
        original_images = images[:4]
        augmented_images = aug_layer(original_images, training=True)

        # 1. Sample Images Augmented (Grid)
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle('Original vs Augmented Images', fontsize=16)

        for i in range(4):
            # Normalize for displaying float16/float32 images correctly
            orig_np = original_images[i].numpy()
            aug_np = augmented_images[i].numpy()

            min_orig, max_orig = np.min(orig_np), np.max(orig_np)
            min_aug, max_aug = np.min(aug_np), np.max(aug_np)

            if (max_orig - min_orig) == 0:
                img_orig = np.zeros_like(orig_np, dtype=np.float32)
            else:
                img_orig = ((orig_np - min_orig) / (max_orig - min_orig)).astype(np.float32)

            if (max_aug - min_aug) == 0:
                img_aug = np.zeros_like(aug_np, dtype=np.float32)
            else:
                img_aug = ((aug_np - min_aug) / (max_aug - min_aug)).astype(np.float32)

            axes[0, i].imshow(img_orig)
            axes[0, i].set_title("Original")
            axes[0, i].axis('off')

            axes[1, i].imshow(img_aug)
            axes[1, i].set_title("Augmented (with Noise/Contrast)")
            axes[1, i].axis('off')

        plt.savefig('sample_images_augmented.png', dpi=300, bbox_inches='tight')
        plt.savefig('noise_comparison.png', dpi=300, bbox_inches='tight') # Captures the noise effect
        plt.show()
        break

plot_augmentations(train_ds, data_augmentation)

# ─── TRAINING & VALIDATION CURVES ─────────────────────────────────────────
# Replace history_head and history_fine with your actual variable names if different
def plot_training_curves(history_head, history_fine):
    acc = history_head.history['accuracy'] + history_fine.history['accuracy']
    val_acc = history_head.history['val_accuracy'] + history_fine.history['val_accuracy']
    loss = history_head.history['loss'] + history_fine.history['loss']
    val_loss = history_head.history['val_loss'] + history_fine.history['val_loss']

    epochs = range(1, len(acc) + 1)
    phase1_end = len(history_head.history['accuracy'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Accuracy Plot
    ax1.plot(epochs, acc, 'b-', label='Training Accuracy')
    ax1.plot(epochs, val_acc, 'r-', label='Validation Accuracy')
    ax1.axvline(x=phase1_end, color='k', linestyle='--', label='Start Phase 2')
    ax1.set_title('Training and Validation Accuracy')
    ax1.legend()

    # Loss Plot
    ax2.plot(epochs, loss, 'b-', label='Training Loss')
    ax2.plot(epochs, val_loss, 'r-', label='Validation Loss')
    ax2.axvline(x=phase1_end, color='k', linestyle='--', label='Start Phase 2')
    ax2.set_title('Training and Validation Loss')
    ax2.legend()

    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

# Example usage:
# plot_training_curves(history_head, history_fine)

# ─── CONFUSION MATRIX & PER-CLASS ACCURACY ────────────────────────────────
def plot_evaluation_metrics(model, test_dataset):
    print("Generating predictions on test set...")
    y_true = []
    y_pred = []

    for images, labels in test_dataset:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=UNIFIED_CLASSES,
                yticklabels=UNIFIED_CLASSES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 2. Per-Class Accuracy
    class_acc = cm.diagonal() / cm.sum(axis=1)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=UNIFIED_CLASSES, y=class_acc, palette='magma')
    plt.title('Per-Class Accuracy')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.1)

    # Add percentage labels
    for i, v in enumerate(class_acc):
        plt.text(i, v + 0.02, f"{v*100:.1f}%", ha='center', fontweight='bold')

    plt.savefig('per_class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=UNIFIED_CLASSES))

plot_evaluation_metrics(model, test_ds)

# ─── QUALITATIVE PREDICTIONS ──────────────────────────────────────────────
def plot_qualitative_predictions(model, test_dataset):
    plt.figure(figsize=(15, 12))

    for images, labels in test_dataset.take(1):
        preds = model.predict(images, verbose=0)

        for i in range(12): # Plot 12 sample predictions
            ax = plt.subplot(3, 4, i + 1)

            # Normalize for display
            img = (images[i].numpy() - np.min(images[i].numpy())) / (np.max(images[i].numpy()) - np.min(images[i].numpy()))
            plt.imshow(img)

            true_idx = np.argmax(labels[i].numpy())
            pred_idx = np.argmax(preds[i])

            true_label = UNIFIED_CLASSES[true_idx]
            pred_label = UNIFIED_CLASSES[pred_idx]
            conf = np.max(preds[i]) * 100

            color = 'green' if true_idx == pred_idx else 'red'

            plt.title(f"Pred: {pred_label} ({conf:.1f}%)\nTrue: {true_label}", color=color, fontsize=10)
            plt.axis('off')

    plt.tight_layout()
    plt.savefig('qualitative_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_qualitative_predictions(model, test_ds)

# ─── UPDATED PHASE 2 WITH MODEL SAVING ────────────────────────────────────
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(LR_FINE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Create a callback to save the best model to disk based on validation accuracy
checkpoint_cb = keras.callbacks.ModelCheckpoint(
    "best_plant_model.keras",
    save_best_only=True,
    monitor="val_accuracy",
    mode="max",
    verbose=1
)

# Early stopping restores the best weights to memory at the end
early_stopping_cb = keras.callbacks.EarlyStopping(
    patience=5,
    restore_best_weights=True,
    monitor="val_accuracy"
)

# Run training with the new checkpoint callback
history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    class_weight=CLASS_WEIGHTS,
    callbacks=[checkpoint_cb, early_stopping_cb]
)

# After training, the model in memory has the best weights.
# Save it as your final artifact.
model.save("final_best_plant_model.keras")
print("✅ Best model successfully saved to 'final_best_plant_model.keras'!")

from google.colab import drive
drive.mount('/content/drive')

# ─── PER-CLASS ACCURACY BAR CHART ─────────────────────────────────────────
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

def plot_per_class_accuracy(model, test_dataset):
    print("Evaluating test set for per-class accuracy...")
    y_true, y_pred = [], []

    # Extract predictions and true labels
    for images, labels in test_dataset:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    # Calculate accuracy per class using the diagonal of the confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    class_acc = cm.diagonal() / cm.sum(axis=1)

    # Plotting
    plt.figure(figsize=(10, 5))
    sns.set_theme(style="whitegrid")
    sns.barplot(x=UNIFIED_CLASSES, y=class_acc, palette='magma')

    plt.title('Per-Class Accuracy on Test Set', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy Score')
    plt.ylim(0, 1.1)

    # Add the exact percentage on top of each bar
    for i, v in enumerate(class_acc):
        plt.text(i, v + 0.02, f"{v*100:.1f}%", ha='center', fontweight='bold', fontsize=11)

    plt.savefig('per_class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_per_class_accuracy(model, test_ds)

# ─── SAMPLE QUALITATIVE PREDICTIONS ───────────────────────────────────────
def plot_sample_predictions(model, test_dataset):
    print("Generating sample predictions...")
    plt.figure(figsize=(16, 12))

    # Take exactly one batch from the test dataset
    for images, labels in test_dataset.take(1):
        preds = model.predict(images, verbose=0)

        for i in range(12): # Show a grid of 12 images
            ax = plt.subplot(3, 4, i + 1)

            # Normalize the image array so matplotlib can display it properly
            img_arr = images[i].numpy()
            img_display = (img_arr - np.min(img_arr)) / (np.max(img_arr) - np.min(img_arr))
            plt.imshow(img_display)

            # Get index of highest probability
            true_idx = np.argmax(labels[i].numpy())
            pred_idx = np.argmax(preds[i])

            # Map index to class names
            true_label = UNIFIED_CLASSES[true_idx]
            pred_label = UNIFIED_CLASSES[pred_idx]
            conf = np.max(preds[i]) * 100

            # Color coding: Green for Correct, Red for Incorrect
            color = 'green' if true_idx == pred_idx else 'red'

            plt.title(f"Pred: {pred_label} ({conf:.1f}%)\nTrue: {true_label}", color=color, fontsize=11, fontweight='bold')
            plt.axis('off')

    plt.tight_layout()
    plt.savefig('sample_predictions_grid.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_sample_predictions(model, test_ds)