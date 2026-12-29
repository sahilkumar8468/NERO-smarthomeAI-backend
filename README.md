# NERO-smarthomeAI-backend

FastAPI + SQLAlchemy + SQLite + Python AI Laboratory backend for the **SmartHome AI — NERO Intelligent Home Automation Platform**.

## AI Modules Included
- **Fuzzy Logic Climate Controller** (`scikit-fuzzy` Mamdani FIS, centroid defuzzification)
- **Supervised Machine Learning** (`LinearRegression` & `RandomForestRegressor`)
- **Unsupervised Learning** (`StandardScaler` + `KMeans`, Elbow & Silhouette)
- **Artificial Neural Network (ANN / MLP)** (`9 -> 64 -> 32 -> 16 -> 1` ReLU architecture)
- **Adversarial Search** (`Minimax` & `Alpha-Beta Pruning` Smart Energy Strategy Challenge)
- **NERO AI Assistant** (Structured intent engine wired to live SQLite & AI engines)

## Local Setup
```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_all_models.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```
Interactive Swagger API docs: `http://127.0.0.1:8001/docs`
