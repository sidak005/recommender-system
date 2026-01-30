import requests
import json

API_URL = "http://localhost:8000"


def test_health():
    response = requests.get(f"{API_URL}/")
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print()


def test_recommendations(user_id: int = 1, top_k: int = 10):
    response = requests.get(f"{API_URL}/recommend/{user_id}?top_k={top_k}")
    print(f"Recommendations for User {user_id}:")
    print(json.dumps(response.json(), indent=2))
    print()


def test_rating(user_id: int = 1, movie_id: int = 1, rating: float = 4.5):
    response = requests.post(
        f"{API_URL}/rate",
        json={"user_id": user_id, "movie_id": movie_id, "rating": rating}
    )
    print("Rating Submission:")
    print(json.dumps(response.json(), indent=2))
    print()


if __name__ == "__main__":
    print("Testing Movie Recommendation API\n")
    print("=" * 50)
    
    try:
        test_health()
        test_recommendations(user_id=1, top_k=5)
        test_rating(user_id=1, movie_id=1, rating=4.5)
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API")
