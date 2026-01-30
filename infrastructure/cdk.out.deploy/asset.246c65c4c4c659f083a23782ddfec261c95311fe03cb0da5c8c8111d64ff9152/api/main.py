import os
import sys
import traceback
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import boto3

_task_root = os.path.dirname(os.path.abspath(__file__))
if _task_root not in sys.path:
    sys.path.insert(0, _task_root)
_parent = os.path.dirname(_task_root)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

from api.models import (
    RecommendationRequest,
    RecommendationResponse,
    RatingRequest,
    RatingResponse,
)

app = FastAPI(title="Movie Recommendation API", version="1.0.0")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    print(f"[ERROR] {exc!r}\n{tb}", flush=True)
    return JSONResponse(status_code=500, content={"message": "Internal server error"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_in_lambda = bool(os.getenv("MODEL_S3_BUCKET") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
s3_client = boto3.client("s3") if _in_lambda else None
dynamodb_client = boto3.resource("dynamodb") if _in_lambda else None

model = None
ratings_df = None
movies_df = None
users_df = None
user_features = None
movie_features = None


def load_data_and_model():
    global model, ratings_df, movies_df, users_df, user_features, movie_features
    from src.model_utils import load_model
    from src.feature_engineering import (
        load_movielens_data,
        engineer_user_features,
        engineer_movie_features,
    )

    if model is None:
        model_path = os.getenv("MODEL_PATH", "models/xgboost_model.pkl")
        if s3_client and os.getenv("MODEL_S3_BUCKET"):
            bucket = os.getenv("MODEL_S3_BUCKET")
            for f in ("xgboost_model.pkl", "feature_names.pkl"):
                local_path = f"/tmp/{f}"
                if not os.path.isfile(local_path):
                    s3_client.download_file(bucket, f"models/{f}", local_path)
            model_path = "/tmp/xgboost_model.pkl"
        model = load_model(model_path)

    if ratings_df is None:
        data_dir = os.getenv("DATA_DIR", "data")
        if s3_client and os.getenv("MODEL_S3_BUCKET") and data_dir == "/tmp/data":
            os.makedirs(data_dir, exist_ok=True)
            bucket = os.getenv("MODEL_S3_BUCKET")
            for f in ("u.data", "u.item", "u.user"):
                local = os.path.join(data_dir, f)
                if not os.path.isfile(local):
                    s3_client.download_file(bucket, f"data/{f}", local)
        ratings_df, movies_df, users_df = load_movielens_data(data_dir)
        user_features = engineer_user_features(ratings_df, users_df)
        movie_features = engineer_movie_features(ratings_df, movies_df)


@app.on_event("startup")
async def startup_event():
    try:
        load_data_and_model()
        print("Model and data loaded.")
    except Exception as e:
        print(f"Warning: Could not load model/data: {e}")


@app.get("/")
async def root():
    return {
        "message": "Movie Recommendation API",
        "status": "healthy",
        "endpoints": {
            "recommend": "/recommend/{user_id}?top_k=10",
            "rate": "POST /rate",
            "docs": "/docs",
        },
    }


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
async def get_recommendations(user_id: int, top_k: int = 10):
    global model, ratings_df, movies_df, user_features, movie_features
    if model is None:
        load_data_and_model()
    if user_id not in user_features["user_id"].values:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")
    user_feat = user_features[user_features["user_id"] == user_id].iloc[0]
    user_rated_movies = set(ratings_df[ratings_df["user_id"] == user_id]["movie_id"].values)
    all_movies = movie_features["movie_id"].values
    unrated_movies = [mid for mid in all_movies if mid not in user_rated_movies]
    if not unrated_movies:
        raise HTTPException(status_code=404, detail="User has rated all movies or no movies available")
    predictions = []
    for movie_id in unrated_movies:
        movie_feat = movie_features[movie_features["movie_id"] == movie_id].iloc[0]
        features_dict = {
            "user_avg_rating": user_feat["user_avg_rating"],
            "user_num_ratings": user_feat["user_num_ratings"],
            "user_rating_std": user_feat["user_rating_std"],
            "user_age": user_feat["user_age"],
            "user_gender": user_feat["user_gender"],
            "movie_avg_rating": movie_feat["movie_avg_rating"],
            "movie_num_ratings": movie_feat["movie_num_ratings"],
            "movie_rating_std": movie_feat["movie_rating_std"],
            "movie_year": movie_feat["movie_year"],
            "user_movie_rating_diff": user_feat["user_avg_rating"] - movie_feat["movie_avg_rating"],
            "user_movie_num_ratings_ratio": user_feat["user_num_ratings"] / (movie_feat["movie_num_ratings"] + 1),
            "genre_match_score": 0.5,
            "year_diff": (movie_features["movie_year"].max() - movie_feat["movie_year"])
            / (movie_features["movie_year"].max() - movie_features["movie_year"].min() + 1),
        }
        for col in movie_feat.index:
            if col.startswith("genre_"):
                features_dict[col] = movie_feat[col]
        pred = model.predict_single(features_dict)
        predictions.append({"movie_id": int(movie_id), "predicted_rating": float(pred)})
    predictions.sort(key=lambda x: x["predicted_rating"], reverse=True)
    top_recs = predictions[:top_k]
    return RecommendationResponse(user_id=user_id, recommendations=top_recs, top_k=len(top_recs))


@app.post("/rate", response_model=RatingResponse)
async def submit_rating(rating: RatingRequest):
    if dynamodb_client and os.getenv("RATINGS_TABLE"):
        table = dynamodb_client.Table(os.getenv("RATINGS_TABLE"))
        table.put_item(
            Item={
                "user_id": rating.user_id,
                "movie_id": rating.movie_id,
                "rating": rating.rating,
                "timestamp": int(datetime.now().timestamp()),
            }
        )
    return RatingResponse(
        success=True,
        message=f"Rating {rating.rating} submitted for movie {rating.movie_id} by user {rating.user_id}",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
