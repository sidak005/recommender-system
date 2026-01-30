from pydantic import BaseModel
from typing import List, Optional

class RecommendationRequest(BaseModel):
    user_id: int
    top_k: int = 10

class RatingRequest(BaseModel):
    user_id: int
    movie_id: int
    rating: float

class RecommendationItem(BaseModel):
    """A single movie recommendation with title and predicted rating."""
    movie_id: int
    title: str
    year: Optional[int] = None
    predicted_rating: float


class RecommendationResponse(BaseModel):
    user_id: int
    message: str = "Top movie recommendations for you (predicted rating 1–5)."
    recommendations: List[RecommendationItem]
    top_k: int

class SimilarMovieItem(BaseModel):
    """A movie similar to the one you asked for."""
    movie_id: int
    title: str
    year: Optional[int] = None
    similarity_score: float  # 0–1, higher = more similar


class SimilarMoviesResponse(BaseModel):
    """Response for 'similar movies' — the main recommender flow."""
    query_movie: str
    query_movie_id: int
    message: str = "Movies similar to the one you entered."
    similar_movies: List[SimilarMovieItem]
    top_k: int


class RatingResponse(BaseModel):
    success: bool
    message: str
