# Heart Disease Prediction API

FastAPI service serving a Random Forest classifier trained on the
[Heart Disease dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset),
containerized with Docker and deployed on Render.

**Live URL:** `https://<your-service>.onrender.com` (docs at `/docs`)

## Project structure
```
app/            FastAPI app (main.py, schemas.py)
model/          heart_model.joblib (trained model)
train.py        training script
Dockerfile
docker-compose.yml
requirements.txt
```

## Train the model
Download `heart.csv` from Kaggle into `data/`, then:
```bash
pip install -r requirements.txt
python train.py data/heart.csv
```

## Run with Docker
```bash
docker-compose build
docker-compose up
```
Swagger UI: http://localhost:8000/docs

## Endpoints
- `GET /health`
- `GET /info`
- `POST /predict`

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 52, "sex": 1, "cp": 0, "trestbps": 125, "chol": 212, "fbs": 0,
  "restecg": 1, "thalach": 168, "exang": 0, "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3
}'
```
Response: `{"heart_disease": true, "probability": 0.87}`

## Deploy on Render
1. Push this repo to GitHub (include `model/heart_model.joblib`).
2. Render → New → Web Service → connect the repo.
3. Language: **Docker**, root directory blank (Dockerfile at root).
4. Deploy, then test `/health`, `/info`, `/predict` on the live URL.
