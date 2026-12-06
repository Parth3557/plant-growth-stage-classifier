---
title: Plant Growth Stage Classifier
emoji: 🌱
colorFrom: green
colorTo: yellow
sdk: docker
pinned: false
license: mit
---

# 🌱 Plant Growth Stage Classifier

AI-powered plant growth stage detection using three deep learning architectures:

- **EfficientNet-B0** — Compact & efficient CNN
- **Vision Transformer (ViT)** — Global context attention
- **ResNet50V2** — Deep residual learning

Upload a plant image and get instant classification with confidence breakdown.

## Tech Stack

- Flask + Gunicorn
- PyTorch (EfficientNet, ViT)
- TensorFlow (ResNet50V2)
- Lazy model loading for memory optimization

## Results

| Model | Dataset | Classes | Accuracy |
|---|---|---|---|
| EfficientNet-B0 | Pomegranate growth stages | 5 (seedling, vegetative, flowering, fruiting, mature) | 92% (validation) |
| ViT-Base/16 | Pomegranate growth stages | 5 | 89.75% (test) |
| ResNet50V2 | Merged Roboflow plant datasets | 4 (germination, vegetative, flowering, harvesting) | 94% (test) |

Full details are in [`Deep_Learning_Project_Report.md`](Deep_Learning_Project_Report.md).

## Project Structure

```
├── app.py                  Flask app serving all three models (lazy loading)
├── templates/index.html    Upload UI with per-class confidence breakdown
├── DL_Project/             EfficientNet-B0: training notebook + Streamlit demo
├── VIT/                    ViT-Base/16: training notebook + Streamlit demo
├── RESTNET50V2/            ResNet50V2 (TensorFlow): training notebook + script
├── Dockerfile              Container for Hugging Face Spaces / any Docker host
└── requirements.txt
```

## Run Locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python app.py                  # open http://127.0.0.1:7860
```

**Model weights are not stored in this repo** (they are 16–350 MB each). Train them with the notebooks, then place them at:

- `DL_Project/best_plant_model.pth` (EfficientNet-B0)
- `VIT/best_vit_plant_model.pth` (ViT)
- `RESTNET50V2/best_plant_model_new.keras` (ResNet50V2)

The ResNet notebook downloads data from Roboflow and reads your key from `ROBOFLOW_API_KEY` (Colab secrets). Never commit API keys.

## Docker

```bash
docker build -t plant-growth .
docker run -p 7860:7860 plant-growth
```

## License

MIT, see [LICENSE](LICENSE).
