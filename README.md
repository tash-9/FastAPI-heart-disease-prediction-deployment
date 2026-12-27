# Heart Disease Prediction API

FastAPI service serving a Random Forest classifier trained on the [Heart Disease dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset), containerized with Docker and deployed on Render.

**Live URL:** https://fastapi-heart-disease-prediction.onrender.com (docs at [`/docs`](https://fastapi-heart-disease-prediction.onrender.com/docs))

## Project structure

```
app/                 FastAPI app (main.py, schemas.py)
model/               heart_model.joblib (trained model)
train.py             training script
Dockerfile
docker-compose.yml
requirements.txt
```

## Train the model

Download `heart.csv` from Kaggle into `data/`, then:

```
pip install -r requirements.txt
python train.py data/heart.csv
```

Use Python 3.11, the same version as the Docker image.

## Run with Docker

```
docker-compose build
docker-compose up
```

Swagger UI: http://localhost:8000/docs

## Endpoints

| Method | Path       | Description                                 |
|--------|------------|---------------------------------------------|
| GET    | `/health`  | Service and model status                    |
| GET    | `/info`    | Model information                           |
| POST   | `/predict` | Returns `heart_disease` and `probability`   |

Example request:

```
curl -X POST https://fastapi-heart-disease-prediction.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"age":52,"sex":1,"cp":0,"trestbps":125,"chol":212,"fbs":0,"restecg":1,"thalach":168,"exang":0,"oldpeak":1.0,"slope":2,"ca":2,"thal":3}'
```

Response:

```
{"heart_disease": true, "probability": 0.79}
```

## Deploy on Render

1. Push this repo to GitHub (include `model/heart_model.joblib`).
2. In Render, choose New > Web Service and connect the repo.
3. Set Language to Docker and leave Root Directory blank.
4. Deploy, then test `/health`, `/info` and `/predict` on the live URL.

## Notes

- In this Kaggle file, `target = 0` corresponds to patients with heart disease. In the API, `heart_disease: true` means disease is present.
- Duplicate rows are removed before the train/test split.
- The free Render instance sleeps when idle, so the first request may take about a minute.