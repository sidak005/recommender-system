# Features include user statistics, movie statistics, and interaction features.

import os
import pandas as pd
import numpy as np
from typing import Tuple

GENRE_COLS = [
    "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
    "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
    "Thriller", "War", "Western",
]


def load_movielens_25m(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load MovieLens 25M format: movies.csv, ratings.csv (or ratings_sample.csv).
    Returns (ratings_df, movies_df, users_df) with same column names as 100K for compatibility.
    """
    ratings_file = "ratings.csv"
    if not os.path.isfile(os.path.join(data_dir, ratings_file)):
        ratings_file = "ratings_sample.csv"
    ratings_df = pd.read_csv(os.path.join(data_dir, ratings_file))
    ratings_df = ratings_df.rename(columns={"userId": "user_id", "movieId": "movie_id"})
    ratings_df = ratings_df[["user_id", "movie_id", "rating", "timestamp"]]

    movies_df = pd.read_csv(os.path.join(data_dir, "movies.csv"))
    movies_df = movies_df.rename(columns={"movieId": "movie_id"})
    # Extract year from title e.g. "Toy Story (1995)"
    movies_df["release_date"] = movies_df["title"].str.extract(r"\((\d{4})\)", expand=False)
    movies_df["movie_year"] = pd.to_numeric(movies_df["release_date"], errors="coerce")
    movies_df["movie_year"] = movies_df["movie_year"].fillna(movies_df["movie_year"].median())
    # Expand genres: "Action|Adventure" -> one column per genre
    for g in GENRE_COLS:
        movies_df[g] = movies_df["genres"].fillna("").str.contains(g, case=False, regex=False).astype(int)
    movies_df = movies_df[["movie_id", "title", "release_date", "movie_year"] + GENRE_COLS]

    # 25M has no user demographics; create minimal users_df for engineer_user_features
    users_df = ratings_df[["user_id"]].drop_duplicates()
    users_df["age"] = 0
    users_df["gender"] = "M"

    return ratings_df, movies_df, users_df


def load_movielens_data(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load MovieLens data. Uses 25M format if movies.csv exists, else 100K (u.data, u.item, u.user).
    """
    if os.path.isfile(os.path.join(data_dir, "movies.csv")):
        return load_movielens_25m(data_dir)
    # Legacy 100K format
    ratings_df = pd.read_csv(
        os.path.join(data_dir, "u.data"),
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    movies_df = pd.read_csv(
        os.path.join(data_dir, "u.item"),
        sep="|",
        encoding="latin-1",
        names=[
            "movie_id", "title", "release_date", "video_release_date",
            "imdb_url", "unknown", "Action", "Adventure", "Animation",
            "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
            "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
            "Thriller", "War", "Western",
        ],
        usecols=["movie_id", "title", "release_date"] + GENRE_COLS,
    )
    users_df = pd.read_csv(
        os.path.join(data_dir, "u.user"),
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )
    return ratings_df, movies_df, users_df


# Engineer features for each user
def engineer_user_features(ratings_df: pd.DataFrame, users_df: pd.DataFrame) -> pd.DataFrame:
    user_features = ratings_df.groupby("user_id").agg({
        "rating": ["mean", "count", "std"]
    }).reset_index()
    
    user_features.columns = ["user_id", "user_avg_rating", "user_num_ratings", "user_rating_std"]
    user_features["user_rating_std"] = user_features["user_rating_std"].fillna(0)
    
    # Merge with user demographics
    user_features = user_features.merge(users_df[["user_id", "age", "gender"]], on="user_id", how="left")
    user_features["user_age"] = user_features["age"]
    user_features["user_gender"] = (user_features["gender"] == "M").astype(int)
    
    # Drop original columns
    user_features = user_features.drop(columns=["age", "gender"])
    
    return user_features


# Engineer features for each movie
def engineer_movie_features(ratings_df: pd.DataFrame, movies_df: pd.DataFrame) -> pd.DataFrame:
    movie_features = ratings_df.groupby("movie_id").agg({
        "rating": ["mean", "count", "std"]
    }).reset_index()
    
    movie_features.columns = ["movie_id", "movie_avg_rating", "movie_num_ratings", "movie_rating_std"]
    movie_features["movie_rating_std"] = movie_features["movie_rating_std"].fillna(0)
    
    # Extract year from release date
    movies_df["movie_year"] = pd.to_datetime(movies_df["release_date"], errors="coerce").dt.year
    movies_df["movie_year"] = movies_df["movie_year"].fillna(movies_df["movie_year"].median())
    
    # Merge with movie info (movie_year may already exist for 25M)
    if "movie_year" not in movies_df.columns:
        movies_df["movie_year"] = pd.to_datetime(movies_df["release_date"], errors="coerce").dt.year
        movies_df["movie_year"] = movies_df["movie_year"].fillna(movies_df["movie_year"].median())
    genre_cols = [c for c in GENRE_COLS if c in movies_df.columns]
    movie_features = movie_features.merge(
        movies_df[["movie_id", "movie_year"] + genre_cols],
        on="movie_id",
        how="left"
    )

    genre_rename = {col: f"genre_{col.lower()}" for col in genre_cols}
    movie_features = movie_features.rename(columns=genre_rename)
    movie_features["movie_year"] = movie_features["movie_year"].fillna(
        movie_features["movie_year"].median()
    )
    return movie_features


def engineer_interaction_features(
    ratings_df: pd.DataFrame,
    user_features: pd.DataFrame,
    movie_features: pd.DataFrame
) -> pd.DataFrame:
    # Merge all features into one dataframe
    df = ratings_df[["user_id", "movie_id", "rating", "timestamp"]].copy()
    
    df = df.merge(user_features, on="user_id", how="left")
    df = df.merge(movie_features, on="movie_id", how="left")
    
    # Interaction features between user and movie
    df["user_movie_rating_diff"] = df["user_avg_rating"] - df["movie_avg_rating"]
    df["user_movie_num_ratings_ratio"] = (
        df["user_num_ratings"] / (df["movie_num_ratings"] + 1)
    )

    df["genre_match_score"] = 0.5
    max_year = df["movie_year"].max()
    min_year = df["movie_year"].min()
    df["year_diff"] = (max_year - df["movie_year"]) / (max_year - min_year + 1)
    
    return df


def create_feature_matrix(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    users_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series]:
    # Create the final feature matrix for training
    user_features = engineer_user_features(ratings_df, users_df)
    movie_features = engineer_movie_features(ratings_df, movies_df)
    df = engineer_interaction_features(ratings_df, user_features, movie_features)
    
    feature_cols = [
        # User features
        "user_avg_rating", "user_num_ratings", "user_rating_std",
        "user_age", "user_gender",
        # Movie features
        "movie_avg_rating", "movie_num_ratings", "movie_rating_std",
        "movie_year",
        # Genre features
        "genre_action", "genre_adventure", "genre_animation", "genre_children",
        "genre_comedy", "genre_crime", "genre_documentary", "genre_drama",
        "genre_fantasy", "genre_film-noir", "genre_horror", "genre_musical",
        "genre_mystery", "genre_romance", "genre_sci-fi", "genre_thriller",
        "genre_war", "genre_western",
        # Interaction features
        "user_movie_rating_diff", "user_movie_num_ratings_ratio",
        "genre_match_score", "year_diff"
    ]
    available_cols = [col for col in feature_cols if col in df.columns]
    X = df[available_cols].copy()
    y = df["rating"].copy()
    X = X.fillna(0)
    
    return X, y, df[["user_id", "movie_id"]]


if __name__ == "__main__":
    print("Loading data")
    ratings_df, movies_df, users_df = load_movielens_data()
    
    print("Engineering features")
    X, y, metadata = create_feature_matrix(ratings_df, movies_df, users_df)
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"\nFeature columns: {list(X.columns)}")
    print(f"\nFirst few rows:\n{X.head()}")
