# CoffeeAI — Intelligent Coffee Fruit Maturity, Yield & Environmental Analysis

![CoffeeAI Project Banner](docs/images/coffee-ai-banner.webp)

**An AI-powered coffee analysis system combining computer vision, machine learning, environmental data, and explainable decision support.**

CoffeeAI is a research-oriented application designed to support coffee fruit maturity assessment and yield estimation. It combines YOLO-based fruit detection, EfficientNet-B0 image classification, hybrid inference, XGBoost-based yield regression, soil and weather data integration, and rule-based crop-health insights.

The project provides a FastAPI backend and an interactive frontend for image-based predictions, analytical reporting, and environmental decision support.

---

## 1. Project Overview

CoffeeAI brings together multiple AI and data-processing components into one application.

### Core Capabilities

| Module | Functionality |
|---|---|
| Fruit Detection | Detects coffee fruits using YOLO |
| Maturity Classification | Classifies coffee fruit maturity using EfficientNet-B0 |
| Hybrid Prediction | Combines detection and classification scores |
| Image Quality Assessment | Validates images before prediction |
| Yield Estimation | Estimates coffee yield using an XGBoost regression model |
| Soil Analysis | Integrates location-based soil information |
| Weather Analysis | Retrieves environmental features with a fallback mechanism |
| Root-Health Insights | Identifies possible soil and weather-related stress factors |
| Prediction Analytics | Maintains prediction history and analytical views |
| API & Reporting | Provides prediction, comparison, QA, and export endpoints |

**Project scope:** CoffeeAI is an academic research prototype. Its predictions and recommendations should be treated as decision-support outputs, not as validated agricultural measurements or professional agronomic diagnoses.

---

## 2. System Architecture

CoffeeAI contains two connected analytical workflows: maturity assessment and environmental yield analysis.

### A. Maturity Prediction Workflow

```mermaid
flowchart TD
    A[Coffee Fruit Image] --> B[Image Validation]
    B --> C[YOLO-Based QA Gate]
    C --> D{Prediction Mode}
    D --> E[YOLO Detection]
    D --> F[EfficientNet Classification]
    D --> G[Hybrid Inference]
    E --> H[Prediction Result]
    F --> H
    G --> H
    H --> I[Prediction History]
    I --> J[Analytics Dashboard]
```

### B. Yield and Environmental Analysis Workflow

```mermaid
flowchart TD
    A[Coffee Fruit Image and Location] --> B[YOLO Fruit Detection]
    B --> C[Visual Feature Extraction]
    C --> D[Weather Feature Retrieval]
    C --> E[Soil Data Retrieval]
    D --> F[Feature Engineering]
    E --> F
    F --> G[XGBoost Yield Estimation]
    E --> H[Soil Quality Adjustment]
    G --> H
    H --> I[Estimated Yield]
    I --> J[Prediction Confidence Heuristic]
    I --> K[Yield and Profit Indicators]
    E --> L[Root Health Analysis]
    D --> L
    C --> L
    L --> M[Insights and Recommendations]
```

The environmental workflow combines image-derived features with soil and weather context. Soil quality is applied as a separate adjustment to the base yield estimate.

---

## 3. Coffee Fruit Maturity Prediction

CoffeeAI supports three prediction modes.

### YOLO-Only Prediction

- Detects coffee fruits in uploaded images.
- Identifies fruit maturity classes.
- Uses detected fruit predictions to determine the overall maturity result.
- Provides object-level bounding boxes and detection information.

### EfficientNet-B0 Classification

- Uses an EfficientNet-B0 image-classification model.
- Classifies the uploaded image into maturity categories.
- Produces class probabilities and a predicted maturity label.
- Provides whole-image classification rather than object-level fruit localization.

### Hybrid Prediction

The hybrid workflow combines YOLO fruit detection with EfficientNet-B0 classification.

1. YOLO detects individual fruits.
2. Detected fruit regions are extracted.
3. EfficientNet-B0 classifies the extracted regions.
4. Model scores are combined through weighted fusion.
5. The resulting scores are used to determine the maturity prediction.

**Configured fusion formula:**

\[
P_{\text{fused}} =
0.65P_{\text{EfficientNet}} +
0.35P_{\text{YOLO}}
\]

The configured EfficientNet weight is 0.65, while the YOLO weight is 0.35.

The fusion configuration describes the implemented approach; it does not independently establish that hybrid inference is more accurate than either individual model.

### Prediction Mode Comparison

| Capability | YOLO | EfficientNet-B0 | Hybrid |
|---|---:|---:|---:|
| Fruit detection | Yes | No | Yes |
| Whole-image classification | No | Yes | No |
| Fruit-crop classification | No | No | Yes |
| Uses both models | No | No | Yes |
| Weighted score fusion | No | No | Yes |
| Bounding-box output | Yes | No | Yes |

### Image Quality Assessment

The application includes an initial QA stage intended to prevent unsuitable images from proceeding through the prediction workflow.

Documented validation criteria include:

- Supported image formats and image-corruption checks.
- File-size validation.
- YOLO-based fruit detection.
- Detection-confidence and bounding-box-area thresholds.

The documented QA thresholds are configurable and should be evaluated against representative valid and invalid images.

---

## 4. Model Evaluation — Maturity Classification

The following results are taken from the model evaluation reports present in the repository.

### EfficientNet-B0


**Verified classification report**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Unripe | 0.92 | 0.88 | 0.90 | 57 |
| Ripe | 0.86 | 0.87 | 0.86 | 52 |
| Overripe | 0.94 | 0.96 | 0.95 | 51 |
| **Macro Average** | **0.91** | **0.90** | **0.90** | **160** |
| **Weighted Average** | **0.91** | **0.91** | **0.91** | **160** |

**Test accuracy: 91%**

The evaluation report contains 160 test samples. The class-wise results indicate relatively balanced performance across the three maturity categories.

### Soil-Fusion Classifier

The repository also contains a separate soil-fusion classification evaluation.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Overripe | 0.00 | 0.00 | 0.00 | 3 |
| Ripe | 0.18 | 1.00 | 0.31 | 4 |
| Unripe | 0.95 | 0.68 | 0.80 | 57 |
| **Macro Average** | **0.38** | **0.56** | **0.37** | **64** |
| **Weighted Average** | **0.86** | **0.67** | **0.73** | **64** |

**Test accuracy: 67.19%**

The evaluation dataset is highly imbalanced, with only three Overripe and four Ripe samples. The model does not demonstrate reliable performance across all maturity classes, particularly for Overripe.

These results should be interpreted in the context of the small and imbalanced test set.

### Evaluation Assets

The repository contains supporting model-evaluation artifacts, including:

- Classification reports.
- Confusion matrices.
- Training curves.
- Model comparison charts.

These artifacts are useful for reviewing model behavior and identifying areas requiring further improvement.

---

## 5. Coffee Yield Estimation

CoffeeAI includes a separate yield-estimation pipeline that combines visual, environmental, and soil-related information.

### Processing Components

**1. Fruit Detection**

YOLO identifies coffee fruits in the uploaded image.

**2. Visual Feature Extraction**

The application derives image-related features, including fruit count and maturity-related information.

**3. Weather Feature Retrieval**

Weather features include:

- Temperature.
- Humidity.
- Daily rainfall.
- Rainfall over the previous 30 days.
- Rainfall over the previous 90 days.
- Average temperature over the previous 30 days.

**4. Soil Data Integration**

Location-based soil information is retrieved through SoilGrids integration.

The soil-analysis workflow considers properties such as:

- Soil pH.
- Clay content.
- Sand content.
- Silt content.
- Soil organic carbon.

**5. Feature Engineering and Yield Regression**

An XGBoost regression model estimates coffee yield using engineered visual and environmental features.

**6. Soil Quality Adjustment**

The application applies a separate soil-quality adjustment to the base yield estimate.

The resulting yield is expressed in kilograms per hectare (kg/ha).

### Yield Model Training

The multimodal training script uses:

- XGBoost regression.
- 11 engineered input features.
- An 80/20 training-test split.
- Five-fold GridSearchCV.
- R²-based hyperparameter selection.
- Early stopping.
- MAE, RMSE, and R² evaluation.

**Important training-data disclosure:** The current multimodal training script generates a synthetic dataset of 1,500 samples using a mathematical yield-generation formula with added noise. Therefore, its training and test data are synthetic rather than independently measured coffee-farm harvest observations.

The model's real-world predictive accuracy has not been established through farm-level validation. Numerical regression scores are not reported here because verified evaluation output values are not currently available.

### Yield Feature Engineering

The training script uses 11 features:

1. Fruit count.
2. Ripeness ratio.
3. Temperature.
4. Humidity.
5. Rainfall over 30 days.
6. Rainfall over 90 days.
7. Interaction feature 1.
8. Interaction feature 2.
9. Interaction feature 3.
10. Rainfall trend.
11. Season.

The runtime pipeline also constructs a soil-index feature. The trained regression model uses the first 11 features, while soil quality is applied separately as an adjustment to the predicted base yield.

---

## 6. Soil, Weather and Crop-Health Analysis

### Soil Data Integration

CoffeeAI integrates location-based soil information to provide additional context for yield estimation and crop-health analysis.

The soil-processing workflow considers:

- pH.
- Clay.
- Sand.
- Silt.
- Soil organic carbon.

Fallback values are used when soil information is unavailable. Consequently, soil-related outputs should be interpreted with awareness of the availability and quality of the underlying data.

### Weather Integration

The weather service supports OpenWeatherMap integration through an API key.

When configured and available, the service retrieves weather information through the external API.

When the API key is missing or a retrieval fails, the application can use deterministic simulated weather values based on location and date.

**Important:** Simulated fallback values are not live weather observations or verified historical measurements. Their use should be distinguished from actual API-retrieved data when interpreting predictions.

### Root-Health Insights

The application includes rule-based analysis of soil, weather, and visual features to identify possible crop stress factors.

The analysis considers factors such as:

- Soil pH.
- Soil organic carbon.
- Soil texture.
- Weather conditions.
- Visual crop characteristics.

### Dynamic Recommendations

The insight-generation components evaluate environmental and visual conditions to produce possible stress indicators and recommendations.

Examples include:

- Soil-condition improvement.
- Organic matter management.
- Mulching.
- Irrigation considerations.
- Drainage improvement.
- Soil pH management.

These outputs are heuristic decision-support recommendations. They are not independently validated diagnoses of plant diseases or root conditions.

![Environmental Data Integration](docs/images/environmental-data.webp)

---

## 7. Yield and Maturity Analytics

CoffeeAI includes prediction history, analytical endpoints, and reporting capabilities.

The application supports:

- Prediction history retrieval.
- Dashboard statistics.
- Model comparison.
- Analytics retrieval.
- CSV export.
- Prediction reporting.
- QA checks.

The frontend provides separate prediction and analytics experiences, while the backend exposes the corresponding API functionality.

### Application Screenshots

**Maturity Prediction**

![CoffeeAI maturity prediction interface](docs/images/maturity_prediction.webp)

**Yield Prediction**

![CoffeeAI yield prediction interface](docs/images/yield_prediction.webp)

**Model Comparison**

![CoffeeAI model and yield comparison](docs/images/Comparision_yield_prediction.webp)

**Backend API Endpoints**

![CoffeeAI backend API endpoints](docs/images/Backend_endpoints.webp)

---

## 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Object Detection | Ultralytics YOLO |
| Image Classification | EfficientNet-B0, PyTorch |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | NumPy, Pandas |
| Backend | FastAPI, Uvicorn |
| Environmental Data | OpenWeatherMap, SoilGrids integration |
| Model Persistence | Joblib, PyTorch model weights |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Matplotlib, Seaborn |
| API Communication | REST, JSON, multipart form-data |

---

## 9. API Endpoints

CoffeeAI exposes REST endpoints through its FastAPI backend.

### Health and Analytics

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend health check |
| GET | `/analytics` | Retrieve analytical information |
| GET | `/dashboard-stats` | Retrieve dashboard statistics |
| GET | `/data/history` | Retrieve prediction history |
| GET | `/data/export/csv` | Export prediction data |

### Prediction and QA

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/qa/check` | Image quality assessment |
| POST | `/predict/yolo` | YOLO-based prediction |
| POST | `/predict/effnet` | EfficientNet-based prediction |
| POST | `/predict/hybrid` | Hybrid maturity prediction |
| POST | `/predict/yield` | Coffee yield estimation |
| POST | `/predict/compare` | Compare prediction approaches |
| POST | `/predict/report` | Generate prediction report |
| POST | `/predict-maturity` | Maturity prediction alias |
| POST | `/predict-yield` | Yield prediction alias |

API request and response fields depend on the corresponding endpoint implementation.

### Interactive API Documentation

Once the backend is running, open:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

---

## 10. Project Structure

```text
Coffee-prediction-clean/
│
├── main.py
├── database.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── inference.py
│   ├── maturity_module.py
│   ├── yield_module.py
│   ├── soil_fusion_model.py
│   ├── soil_service.py
│   ├── weather_service.py
│   ├── root_health_explainer.py
│   ├── yield_explainer.py
│   ├── dynamic_explainer.py
│   ├── comparative_explainer.py
│   ├── analytics_service.py
│   ├── batch_service.py
│   └── csv_storage.py
│
├── frontend/
│
├── models/
│   ├── yolo/
│   │   └── best.pt
│   ├── effnet/
│   │   ├── classification_report.txt
│   │   ├── confusion_matrix.png
│   │   ├── training_curves.png
│   │   └── effnet/
│   │       └── best.pth
│   ├── soil_fusion/
│   │   ├── classification_report.txt
│   │   ├── comparison_chart.png
│   │   ├── comparison_report.json
│   │   ├── confusion_matrix.png
│   │   └── soil_fusion_best.pth
│   └── yield/
│       ├── feature_names.joblib
│       └── yield_model.joblib
│
├── data/
│
├── docs/
│   └── images/
│       ├── coffee-ai-banner.webp
│       ├── Backend_endpoints.webp
│       ├── Comparision_yield_prediction.webp
│       ├── environmental-data.webp
│       ├── maturity_prediction.webp
│       └── yield_prediction.webp
│
├── train_yield_model.py
└── train_multimodal_yield.py
```

This is a high-level representation of the relevant application and model assets. Additional datasets, configuration files, and supporting modules are present in the repository.

---

## 11. Getting Started

### Prerequisites

- Python 3.11 recommended.
- Git.
- A compatible Python environment.
- Required model weights and datasets, where applicable.
- An OpenWeatherMap API key for live weather integration.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/SahanaK17/Coffee_Fruit_Prediction.git
cd Coffee_Fruit_Prediction
```

### Step 2 — Create a Virtual Environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Some dependencies, particularly PyTorch and OpenCV, may require environment-specific installation adjustments.

### Step 4 — Configure Weather Integration

For live weather retrieval, configure the OpenWeatherMap API key using the environment variable:

```text
OPENWEATHERMAP_API_KEY=your_api_key
```

The weather service supports fallback behavior when the external API is unavailable.

Do not commit API keys or other secrets to GitHub.

### Step 5 — Verify Model Files

Check that the required trained model files are present:

```text
models/
├── yolo/
│   └── best.pt
├── effnet/
│   └── effnet/
│       └── best.pth
├── soil_fusion/
│   └── soil_fusion_best.pth
└── yield/
    ├── yield_model.joblib
    └── feature_names.joblib
```

Model paths and availability should be checked against the application's configuration before running predictions.

### Step 6 — Start the Backend

From the project root:

```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Backend address:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Use the reload option for local development rather than production deployment.

### Step 7 — Open the Frontend

The frontend is located in the `frontend/` directory.

Follow the frontend's existing entry point and API configuration to launch the interface. Ensure the configured API base URL points to the running backend.

---

## 12. Limitations and Future Improvements

CoffeeAI is a research prototype, and several areas require further validation.

### Current Limitations

- The yield regression training script currently generates synthetic training data rather than using independently measured farm-level harvest records.
- Yield-model performance requires evaluation against real agricultural observations.
- The soil-fusion classification report shows limited minority-class performance and a small, imbalanced test set.
- Live weather retrieval depends on API availability and configuration; simulated fallback values may be used.
- Soil-data availability and fallback values can influence environmental analysis.
- Root-health insights and recommendations are based on heuristic rules rather than independently validated agronomic diagnoses.
- Hybrid prediction performance should be evaluated against both individual models using the same held-out dataset.
- Confidence and prediction-quality indicators should not be interpreted as calibrated probabilities without calibration testing.

### Future Improvements

- Train and evaluate yield models using real coffee-farm datasets.
- Improve minority-class maturity classification.
- Evaluate YOLO, EfficientNet, and hybrid prediction on identical test samples.
- Calibrate prediction confidence scores.
- Improve soil and weather data reliability.
- Validate crop-health recommendations with agricultural domain experts.
- Add reproducible evaluation reports and experiment tracking.
- Improve deployment, monitoring, and automated testing.

---

## 13. Research and Project Context

CoffeeAI explores how computer vision and environmental data can be combined to support coffee fruit maturity assessment and yield-related analysis.

The project brings together:

- Object detection and image classification.
- Hybrid model inference.
- Image-based feature extraction.
- Environmental data retrieval.
- Soil-quality analysis.
- Machine-learning-based yield estimation.
- Explainable, rule-based decision support.
- REST API development and analytical reporting.

The emphasis is on integrating multiple AI and software-engineering components into a unified application while documenting the limitations of the current models and datasets.

---

## 14. Citation

If referencing this implementation in academic work, use the repository URL and verify the citation details against the version being cited.

```bibtex
@software{coffeeai,
  title = {CoffeeAI: Coffee Fruit Maturity and Yield Analysis},
  author = {Sahana K},
  year = {2026},
  url = {https://github.com/SahanaK17/Coffee_Fruit_Prediction}
}
```

---

## 15. Acknowledgements

- **Ultralytics** — YOLO object-detection framework.
- **EfficientNet** — Efficient convolutional neural network architecture.
- **PyTorch** — Deep-learning framework.
- **Scikit-learn** — Machine-learning utilities and evaluation.
- **XGBoost** — Gradient-boosting framework.
- **FastAPI** — Backend API framework.
- **OpenWeatherMap** — Weather data integration.
- **SoilGrids** — Soil information source.

Dataset attribution and usage must follow the original dataset providers' licensing and citation requirements.

---

## Project Status

**Research prototype — AI-based coffee fruit maturity and yield analysis.**

CoffeeAI integrates computer vision, machine learning, environmental data processing, and API-based application development into a unified research project.

The current implementation demonstrates the integration of these components. Further real-world validation is required before treating its predictions or recommendations as production-ready agricultural outputs.

**Repository:** https://github.com/SahanaK17/Coffee_Fruit_Prediction