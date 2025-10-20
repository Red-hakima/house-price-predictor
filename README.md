<<<<<<< HEAD
# 🏠 House Price Predictor

AI-powered house price prediction with interactive visualizations.

## Features

- 📊 Random Forest ML model
- 💰 Price predictions with confidence intervals
- 📈 Interactive feature analysis
- 🎨 Beautiful Gradio interface
- 🐳 Fully containerized with Docker

## Quick Start

### Local Installation
```bash
# Clone repository
git clone https://github.com/hakima1reddad/house-price-predictor.git
cd house-price-predictor

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Generate data and train model
python generate_data.py
python train.py

# Run app
python app.py
```

Visit: http://localhost:7860

### Docker
```bash
# Build
docker build -t house-price-predictor .

# Run
docker run -p 7860:7860 house-price-predictor
```

### Using Pre-built Image
```bash
docker run -p 7860:7860 hakima1reddad/house-price-predictor:v1
```

## How It Works

1. **Data Generation**: Creates synthetic housing dataset
2. **Model Training**: Random Forest Regressor with 100 trees
3. **Prediction**: Provides price estimate with 80% confidence interval
4. **Visualization**: Shows feature importance and prediction analysis

## Tech Stack

- Python 3.11
- Scikit-learn (Random Forest)
- Gradio (UI)
- Pandas & NumPy (Data processing)
- Matplotlib & Seaborn (Visualization)
- Docker (Containerization)

## Live Demo

🌐 [Try it on HuggingFace Spaces](https://huggingface.co/spaces/hakima1reddad/House-Price-Predictor)

## License

MIT License

## Author

Hakima Reddad
=======
---
title: House Price Predictor
emoji: 🏠
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
---