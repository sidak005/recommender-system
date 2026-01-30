import os
import re
import sys
import traceback
from datetime import datetime
from typing import Annotated

import numpy as np

from pydantic import BeforeValidator
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.openapi.docs import get_swagger_ui_html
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
    RecommendationItem,
    SimilarMoviesResponse,
    SimilarMovieItem,
    RatingRequest,
    RatingResponse,
)

app = FastAPI(
    title="Movie Recommendation API",
    version="1.0.0",
    docs_url=None,  # we serve custom /docs below so Swagger fetches /prod/openapi.json
)


@app.get("/docs", include_in_schema=False)
async def swagger_ui_html() -> HTMLResponse:
    """Serve Swagger UI; fetch schema from /prod/openapi.json so it works behind API Gateway stage."""
    return get_swagger_ui_html(
        openapi_url="/prod/openapi.json",
        title=f"{app.title} - Swagger UI",
    )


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
            # 25M: movies.csv + ratings_sample.csv; 100K: u.data, u.item, u.user
            for f in ("movies.csv", "ratings_sample.csv", "u.data", "u.item", "u.user"):
                local = os.path.join(data_dir, f)
                if not os.path.isfile(local):
                    try:
                        s3_client.download_file(bucket, f"data/{f}", local)
                    except Exception:
                        pass  # skip if not in S3 (e.g. still on 100K)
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
        "message": "Movie recommender: enter a movie name and get similar movies recommended.",
        "status": "healthy",
        "how_to_use": "Open /try in your browser — type a movie name, click the button, get similar movies.",
        "endpoints": {
            "try_it_page": "GET /try  ← enter a movie name here",
            "similar_movies": "GET /similar?movie=<movie name>&top_k=5",
            "recommend_for_user": "GET /recommend/{user_id}?top_k=10",
            "rate": "POST /rate",
            "docs": "/docs",
        },
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


def _load_try_page_html() -> str:
    """Load the try-it HTML page from api/try_page.html (same dir as this module)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "try_page.html")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/try", response_class=HTMLResponse)
async def try_page():
    """Simple page where a user can enter a movie name and get similar movies."""
    return HTMLResponse(_load_try_page_html())


def _ensure_data_loaded():
    """Load model and data from S3 if not already loaded."""
    global model, ratings_df, movies_df, user_features, movie_features
    if model is None:
        try:
            load_data_and_model()
        except Exception as e:
            print(f"[ERROR] load_data_and_model failed: {e}", flush=True)
            raise HTTPException(
                status_code=503,
                detail=(
                    "Model or data not loaded. Upload model and MovieLens 25M data (movies.csv, ratings_sample.csv) to S3. See DEPLOYMENT.md Step 6."
                ),
            ) from e
    if model is None or movie_features is None or movies_df is None:
        raise HTTPException(
            status_code=503,
            detail="Model or data not loaded. Upload model and data files to the S3 bucket.",
        )


def _parse_top_k(v: object) -> int:
    """Accept int or string; if string, take leading digits (e.g. '5' or '5https://...' -> 5)."""
    if isinstance(v, int):
        return max(1, min(100, v))
    if isinstance(v, str):
        m = re.match(r"^(\d+)", v.strip())
        if m:
            return max(1, min(100, int(m.group(1))))
    raise ValueError("top_k must be an integer (e.g. 5 or 10)")


TopK = Annotated[int, BeforeValidator(_parse_top_k)]  # e.g. "5" or "5https://..." -> 5


@app.get("/similar", response_model=SimilarMoviesResponse)
async def get_similar_movies(movie: str, top_k: TopK = 5):
    """
    **Main recommender flow:** Enter a movie name (or ID), get similar movies recommended.
    Example: GET /similar?movie=Star Wars&top_k=5
    """
    _ensure_data_loaded()
    global movies_df, movie_features
    movie = movie.strip()
    if not movie:
        raise HTTPException(status_code=400, detail="Provide a movie name or ID, e.g. ?movie=Star Wars")
    # Resolve movie to movie_id
    query_movie_id = None
    query_title = None
    if movie.isdigit():
        mid = int(movie)
        row = movies_df[movies_df["movie_id"] == mid]
        if row.empty:
            raise HTTPException(status_code=404, detail=f"No movie with ID {mid}")
        query_movie_id = mid
        query_title = str(row.iloc[0]["title"]).strip()
    else:
        # Search by title (case-insensitive substring)
        title_lower = movie.lower()
        matches = movies_df[
            movies_df["title"].astype(str).str.lower().str.contains(title_lower, na=False)
        ]
        if matches.empty:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No movie found matching '{movie}'. "
                    "Try: Avengers, Star Wars, Titanic, Inception, Toy Story."
                ),
            )
        if len(matches) > 1:
            # Prefer exact match, else first match
            exact = matches[matches["title"].astype(str).str.lower() == title_lower]
            row = exact.iloc[0] if not exact.empty else matches.iloc[0]
        else:
            row = matches.iloc[0]
        query_movie_id = int(row["movie_id"])
        query_title = str(row["title"]).strip()
    # Get query movie's genre vector and year
    q = movie_features[movie_features["movie_id"] == query_movie_id]
    if q.empty:
        raise HTTPException(status_code=404, detail=f"Movie {query_title} not in feature set.")
    q_row = q.iloc[0]
    genre_cols = [c for c in movie_features.columns if c.startswith("genre_")]
    q_genre = q_row[genre_cols].values.astype(float)
    q_year = float(q_row["movie_year"])
    # Score all other movies by genre overlap + year similarity
    year_range = max(
        movie_features["movie_year"].max() - movie_features["movie_year"].min(), 1
    )
    scores = []
    for _, m_row in movie_features.iterrows():
        mid = int(m_row["movie_id"])
        if mid == query_movie_id:
            continue
        m_genre = m_row[genre_cols].values.astype(float)
        genre_sim = float(np.dot(q_genre, m_genre)) / (
            np.linalg.norm(q_genre) * np.linalg.norm(m_genre) + 1e-9
        )
        year_diff = abs(float(m_row["movie_year"]) - q_year)
        year_sim = 1.0 / (1.0 + year_diff / max(year_range * 0.2, 1))
        score = 0.7 * genre_sim + 0.3 * year_sim
        scores.append((mid, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    top = scores[:top_k]
    # Build response with titles
    similar_items = []
    for mid, score in top:
        row = movies_df[movies_df["movie_id"] == mid]
        title = "Unknown"
        year = None
        if not row.empty:
            title = str(row.iloc[0]["title"]).strip()
        mf = movie_features[movie_features["movie_id"] == mid]
        if not mf.empty:
            year = int(mf.iloc[0]["movie_year"])
        similar_items.append(
            SimilarMovieItem(
                movie_id=mid,
                title=title,
                year=year,
                similarity_score=round(score, 2),
            )
        )
    return SimilarMoviesResponse(
        query_movie=query_title,
        query_movie_id=query_movie_id,
        message=f"Movies similar to '{query_title}' (by genre and year).",
        similar_movies=similar_items,
        top_k=len(similar_items),
    )


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
async def get_recommendations(user_id: int, top_k: TopK = 10):
    """Get personalized movie recommendations for a user (by user ID)."""
    _ensure_data_loaded()
    global ratings_df, movies_df, user_features, movie_features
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
    top_recs_raw = predictions[:top_k]
    # Enrich with movie title and year so the response is clear (movie recommender)
    top_recs = []
    for rec in top_recs_raw:
        mid = rec["movie_id"]
        title = "Unknown"
        year = None
        if movies_df is not None:
            row = movies_df[movies_df["movie_id"] == mid]
            if not row.empty:
                title = str(row.iloc[0]["title"]).strip()
        if movie_features is not None:
            mf = movie_features[movie_features["movie_id"] == mid]
            if not mf.empty:
                year = int(mf.iloc[0]["movie_year"])
        top_recs.append(
            RecommendationItem(
                movie_id=mid,
                title=title,
                year=year,
                predicted_rating=round(rec["predicted_rating"], 2),
            )
        )
    return RecommendationResponse(
        user_id=user_id,
        message="Top movie recommendations for you (predicted rating 1–5).",
        recommendations=top_recs,
        top_k=len(top_recs),
    )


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
