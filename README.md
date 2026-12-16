# 🌱 AgriSmart AI — Smart Agriculture App


[![CI](https://github.com/Amna-Aziz/Smart-Agriculture-App/actions/workflows/ci.yml/badge.svg)](https://github.com/Amna-Aziz/Smart-Agriculture-App/actions/workflows/ci.yml)
An AI-powered decision support system for farmers, built with **Streamlit** and a fine-tuned **ResNet50** model. Upload a photo of a plant leaf to identify disease, get a treatment plan in **English or Urdu**, check soil nutrient advice, and see live weather guidance for sowing and spraying.

🚀 **Live demo:** [agrismart-ai-amna.streamlit.app](https://agrismart-ai-amna.streamlit.app/)

## 📸 Screenshots

### Home — leaf diagnosis with the animated Agri Agent
![AgriSmart AI home screen](docs/screenshots/home.png)

### Diagnosis result — severity banner, confidence ring & top predictions
![Diagnosis result screen](docs/screenshots/result.png)

### Soil advisory & fertilizer calculator
![Soil advisory screen](docs/screenshots/soil.png)

## ✨ Features

- **🍃 Leaf disease diagnosis** — ResNet50 image classification across **19 disease/healthy classes** for apple, corn (maize), grape, potato, and tomato, with model confidence, estimated affected area, spread risk, and treatment urgency.
- **📋 Treatment action plans** — a recommended action plan for every supported class, downloadable as a **PDF or text report**.
- **🔍 Severity overlay** — a visual heatmap-style overlay highlighting likely discolored spots on the uploaded leaf.
- **🤖 Second opinion** — optional cross-check of the diagnosis through a Hugging Face inference model.
- **🔊 Audio report** — listen to the diagnosis report (text-to-speech), useful in the field.
- **🧪 Soil advisory** — nutrient recommendations based on soil values.
- **🌤️ Weather engine** — live weather via OpenWeatherMap, with sowing advice and a spray-window status based on temperature, humidity, and rain.
- **🌐 Bilingual UI** — full English / اردو interface switch.
- **🕘 Session history** — recent diagnoses kept in the sidebar, with JSON save/restore.
- **🌾 Wheat & rice models** — specialized Hugging Face ONNX classifiers (wheat: 11 classes incl. leaf/stripe/stem rust; rice: 10 classes incl. blast and bacterial leaf blight), selected from the crop picker and run locally.
- **📸 Photo guide & quality check** — how to take a good leaf photo, with blur/dark/bright warnings.
- **📚 Disease library** — every supported disease with symptoms, treatment and prevention, searchable.
- **🧪 Spray quantity calculator** — total product, water and tank count from the label dose.
- **💬 WhatsApp sharing & feedback** — send the report on WhatsApp and rate the diagnosis.
- **🌧️ Weather alerts** — free Open-Meteo weather (no API key) with rain, fungal-risk, heat, wind and spray-window alerts.
- **📱 Phone install guide** — add AgriSmart to the home screen like an app.

## 🧬 Supported classes (19)

| Crop | Classes |
| --- | --- |
| Apple | Apple scab, Black rot, Cedar apple rust, Healthy |
| Corn (maize) | Cercospora leaf spot / Gray leaf spot, Common rust, Northern Leaf Blight, Healthy |
| Grape | Black rot, Esca (Black Measles), Leaf blight (Isariopsis Leaf Spot), Healthy |
| Potato | Early blight, Late blight |
| Tomato | Bacterial spot, Late blight, Septoria leaf spot, Target Spot, Tomato mosaic virus |

## 🛠️ Tech stack

- **Python** + **Streamlit** for the web app
- **TensorFlow / Keras (ResNet50)** for plant disease classification
- **Pillow / NumPy** for image handling and the severity overlay
- **ReportLab** for PDF report export
- **gTTS** for audio reports
- **OpenWeatherMap API** for live weather
- **Hugging Face Inference** for the optional second-opinion check

## 🚀 Getting started

### 1. Clone the repository (with Git LFS)

The trained model (`resnet_plant_disease_model.pkl`, ~173 MB) is stored with Git LFS, so make sure [Git LFS](https://git-lfs.com/) is installed first:

```bash
git lfs install
git clone https://github.com/Amna-Aziz/Smart-Agriculture-App.git
cd Smart-Agriculture-App
git lfs pull
```

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add your API keys (optional but recommended)

Create `.streamlit/secrets.toml` (this file is git-ignored — never commit real keys):

```toml
OPENWEATHER_API_KEY = "your-openweathermap-api-key"
HF_API_TOKEN = "your-huggingface-token"
```

- `OPENWEATHER_API_KEY` enables the live weather engine.
- `HF_API_TOKEN` (with Inference Providers permission) enables the second-opinion check.

The leaf diagnosis, soil advisory, and reports work without these keys.

### 4. Run the app

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## 📁 Project structure

```
Smart-Agriculture-App/
├── app.py                              # Streamlit app: UI, diagnosis, soil, weather, reports
├── requirements.txt                    # Python dependencies
├── resnet_plant_disease_model.pkl      # Fine-tuned ResNet50 model (Git LFS)
└── .streamlit/
    └── config.toml                     # App theme
```

## ⚠️ Disclaimer

This app is a decision-support tool, not a replacement for professional agricultural advice. Disease predictions depend on image quality and only cover the 19 classes listed above — a clear, close-up photo of an affected leaf gives the best results. Always confirm treatment decisions, especially chemical sprays, with a local agriculture expert and follow label instructions.

## 👩‍💻 Author

**Amina Aziz** — [github.com/Amna-Aziz](https://github.com/Amna-Aziz)

## 🗂️ Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (hero, tabs, diagnosis flow) |
| `models.py` | Primary ResNet50 + Hugging Face second-opinion model loading |
| `agrismart_logic.py` | Pure calculations (severity, spray status, soil, fertilizer) |
| `data.py` | Disease names, treatments and assistant responses (EN/Urdu) |
| `translations.py` | Urdu UI translation tables |
| `assistant.py` | Rule-based Agri Assistant chat |
| `weather_advice.py` | Seasonal sowing advice |
| `report.py` | PDF diagnosis report + severity overlay |
| `agent_ui.py` | Animated 3D Agri Agent |
| `tests/` | Unit tests (run in CI on every push) |

## 🧪 Development & Testing

Pure calculation logic (severity badges, spray-weather status, soil advisories and the NPK fertilizer calculator) lives in `agrismart_logic.py`, free of Streamlit/TensorFlow imports so it can be tested quickly.

```bash
pip install pytest ruff
ruff check .
pytest -q
```

GitHub Actions runs the same checks on every push to `main` and on pull requests.

## 🧪 Model card & limitations

- Primary model: fine-tuned ResNet50, 19 classes (apple, corn, grape, potato, tomato).
- Second opinion: MobileNetV2 (38 PlantVillage classes) running locally via ONNX.
- Specialized models: wheat (11 classes), rice (10 classes) and cotton (4 classes,
  DenseNet-121 converted to ONNX) from Hugging Face, running locally.
- Lab-photo accuracy does not guarantee field accuracy. Lighting, background,
  cultivar and unseen diseases can change results, and two models can disagree —
  the app shows a caution in that case.
- Always confirm with a local agriculture expert before spraying.
- Feedback: 👍/👎 in the app. With Supabase secrets configured
  (`SUPABASE_URL`, `SUPABASE_KEY`) feedback is stored in a `feedback` table;
  otherwise wrong results can be reported as a GitHub issue from the app.
- Installable PWA page: https://amna-aziz.github.io/Smart-Agriculture-App/
