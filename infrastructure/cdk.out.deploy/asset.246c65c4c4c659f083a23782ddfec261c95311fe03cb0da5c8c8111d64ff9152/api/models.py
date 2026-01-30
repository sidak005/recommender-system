from pydantic import BaseModel
from typing import List, Optional

class RecommendationRequest(BaseModel):
    user_id: int
    top_k: int = 10

class RatingRequest(BaseModel):
    user_id: int
    movie_id: int
    rating: float

class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[dict]
    top_k: int

class RatingResponse(BaseModel):
    success: bool
    message: str
