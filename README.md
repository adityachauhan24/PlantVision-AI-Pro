# 🌿 PlantVision AI Pro

**Plant Disease Classification and Affected-Region Segmentation | Full-Stack Deep Learning Application**

[![Live Demo](https://img.shields.io/badge/Live%20App-Vercel-black?logo=vercel)](https://plant-vision-ai-pro.vercel.app/)
[![API](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)](https://plantvision-ai-pro.onrender.com/docs)
[![Models](https://img.shields.io/badge/Models-Hugging%20Face-FFD21E?logo=huggingface)](https://huggingface.co/aditya24072006/plantvision-ai-pro-models)

PlantVision AI Pro is an end-to-end AI application that accepts a leaf photograph, predicts a PlantVillage plant-health category, and visualizes regions identified by a separate binary segmentation model. It integrates a React frontend with a FastAPI backend and TensorFlow/Keras models.

> **Disclaimer:** This is an educational research project, not a validated agricultural diagnostic service. Predictions may be incorrect, especially on unfamiliar plants, conditions, or real-world field photographs.

## 🔗 Live Links

| Resource | URL |
|---|---|
| Web application | [PlantVision AI Pro](https://plant-vision-ai-pro.vercel.app/) |
| Swagger / API docs | [Render FastAPI](https://plantvision-ai-pro.onrender.com/docs) |
| Model weights | [Hugging Face Hub](https://huggingface.co/aditya24072006/plantvision-ai-pro-models) |
| Source repository | [GitHub](https://github.com/adityachauhan24/PlantVision-AI-Pro) |

## ✨ Features

- Upload a leaf image in JPG, PNG, or WebP format (API limit: 10 MB).
- Classify images across **39 PlantVillage categories**, encompassing **14 crop types and a background class**.
- Display predicted crop / condition and model confidence.
- Highlight potential affected regions with a red segmentation overlay.
- Show original and highlighted images side by side.
- Handle healthy categories, background predictions, loading and request errors.
- Provide a documented REST endpoint for inference.

## 🧠 AI Models and Evaluation

| Task | Architecture | Held-out evaluation |
|---|---|---|
| Plant disease classification | Fine-tuned **EfficientNetB0** | **97.24% accuracy**; **96.70% macro F1** |
| Binary affected-region segmentation | Fine-tuned **MobileNetV2 U-Net** | **0.6432 mean Dice**; **0.5209 IoU** |

**Classifier:** 39 classes; held-out PlantVillage test set: **8,310 images**; macro precision **97.18%**, macro recall **96.50%**.

**Segmenter:** evaluated on a separate PlantSeg test split; precision **0.6647**, recall **0.7308**, mask threshold **0.35**.

> These metrics refer to the respective datasets and do **not** guarantee generalization to real agricultural environments. The binary segmentation mask does not independently validate the predicted disease. The confidence score is not necessarily calibrated.

### Model Storage

The trained weights are hosted on [Hugging Face](https://huggingface.co/aditya24072006/plantvision-ai-pro-models) rather than committed to GitHub:

```text
plantvillage_multicrop_clean_finetuned.keras   # EfficientNetB0 classifier
plantseg_mobilenetv2_finetuned.keras            # MobileNetV2 U-Net segmenter
```

Class names are stored in `reports/multicrop_clean_classes.json`.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| API | Python, FastAPI, Uvicorn |
| Machine learning | TensorFlow / Keras |
| Computer vision | EfficientNetB0, MobileNetV2 U-Net, Pillow, NumPy |
| Deployment | Vercel (frontend), Render (backend) |
| Model artifacts | Hugging Face Hub |
| Version control | Git and GitHub |

## 🏗️ Architecture

```text
User uploads an image
        |
        v
React + Vite (Vercel)
        |
        | POST /predict (multipart/form-data)
        v
FastAPI (Render)
        |
        +----> EfficientNetB0 classifier ---> disease + confidence
        |
        +----> MobileNetV2 U-Net -----------> affected-region overlay
        |
        v
JSON response: disease, confidence, overlay_image (Base64 PNG)
        |
        v
React displays analysis result

Hugging Face Hub --(models downloaded during build)--> Render
```

## 📁 Repository Structure

```text
PlantVision-AI-Pro/
├── backend/
│   ├── __init__.py
│   ├── main.py                 # FastAPI routes, image validation, CORS
│   └── inference.py            # Classifier + segmenter inference
├── frontend/
│   └── src/
│       ├── App.jsx             # UI, uploads, inference request
│       └── App.css
├── src/                         # Model training and evaluation scripts
├── reports/                     # Class mapping and evaluation results
├── experiments/                 # Experiments and archive
├── models/                      # Local trained weights (Git-ignored)
├── requirements.txt
└── README.md
```

Some datasets, generated reports, and model checkpoints are intentionally excluded from source control.

## 🚀 Run Locally

### 1. Clone

```bash
git clone https://github.com/adityachauhan24/PlantVision-AI-Pro.git
cd PlantVision-AI-Pro
```

### 2. Prepare Python environment

Python 3.12 is recommended.

**Windows PowerShell:**

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> For CPU-only deployment, use a compatible `tensorflow-cpu` package instead of installing both `tensorflow` and `tensorflow-cpu`. Keep the dependency list consistent with your environment.

### 3. Download trained models

Create a `models/` folder in the repository root and save these files there **without renaming**:

```bash
mkdir -p models
curl -fL 'https://huggingface.co/aditya24072006/plantvision-ai-pro-models/resolve/main/plantvillage_multicrop_clean_finetuned.keras' -o models/plantvillage_multicrop_clean_finetuned.keras
curl -fL 'https://huggingface.co/aditya24072006/plantvision-ai-pro-models/resolve/main/plantseg_mobilenetv2_finetuned.keras' -o models/plantseg_mobilenetv2_finetuned.keras
```

You can also download them manually from the [Files and versions](https://huggingface.co/aditya24072006/plantvision-ai-pro-models/tree/main) page.

### 4. Start FastAPI backend

From project root:

```bash
python -m uvicorn backend.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

### 5. Start React frontend

In another terminal:

```bash
cd frontend
npm install
```

Create a file `frontend/.env.local` with:

```dotenv
VITE_API_URL=http://127.0.0.1:8000
```

Start Vite:

```bash
npm run dev
```

Open the local URL printed by Vite, usually http://localhost:5173.

## 📡 API Reference

### `GET /`

```json
{"message": "PlantVision AI Backend Working"}
```

### `POST /predict`

Content type: `multipart/form-data`. Required field: `file`. Accepted types: JPEG, PNG, WebP. Upload limit: 10 MB.

```bash
curl -X POST 'http://127.0.0.1:8000/predict' -F 'file=@leaf.jpg'
```

**Example response** (illustrative; the Base64 string is abbreviated):

```json
{
  "disease": "Apple   Apple Scab",
  "confidence": 99.71,
  "overlay_image": "iVBORw0KGgo..."
}
```

`overlay_image` is a Base64-encoded PNG, not a hosted image URL. The React app displays it with the `data:image/png;base64,` prefix.

**Inference preprocessing:** classifier uses RGB 224×224 with pixel range 0–255 (EfficientNet includes internal preprocessing); segmenter uses RGB 224×224 normalized to 0–1 with a 0.35 mask threshold.

## ☁️ Deployment Setup

**Render backend:** Python web service, start command:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

The deployment build must install dependencies and download both `.keras` files into `models/` from Hugging Face before starting the app. CORS must allow `https://plant-vision-ai-pro.vercel.app`.

**Vercel frontend:** configure the Production environment variable and redeploy:

```dotenv
VITE_API_URL=https://plantvision-ai-pro.onrender.com
```

Do not append `/predict` to `VITE_API_URL`: the frontend appends the route automatically.

Render's free tier may spin down during inactivity and has limited CPU/RAM resources.

## ⚠️ Limitations and Future Improvements

- Domain shift: PlantVillage test accuracy does not establish reliability on field images.
- The 39-category classifier cannot reliably recognize unsupported crops or diseases.
- Segmentation quality is experimental (mean Dice ≈ 0.64).
- Inference may be slow after a Render free-tier cold start.
- Potential future work: field-data evaluation, out-of-distribution detection, calibrated confidence, more robust segmentation, and lighter-weight inference.

---

**Built as an end-to-end deep learning and full-stack deployment project.**
