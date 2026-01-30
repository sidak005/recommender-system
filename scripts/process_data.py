import os
import sys
import pandas as pd
import pickle

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_engineering import load_movielens_data, create_feature_matrix

# For MovieLens 25M: sample size for training (full 25M is too large)
TRAIN_SAMPLE = 2_000_000
# Sample for API/Lambda (must fit in memory)
API_RATINGS_SAMPLE = 1_000_000


def main():
    data_dir = "data"
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)

    ratings_df, movies_df, users_df = load_movielens_data(data_dir)
    print(f"Ratings: {len(ratings_df)}, Movies: {len(movies_df)}, Users: {len(users_df)}")

    # For 25M: save a smaller ratings sample for the API (Lambda can't load 25M rows)
    if os.path.isfile(os.path.join(data_dir, "movies.csv")) and len(ratings_df) > API_RATINGS_SAMPLE:
        sample = ratings_df.sample(n=API_RATINGS_SAMPLE, random_state=42)
        sample_path = os.path.join(data_dir, "ratings_sample.csv")
        sample.to_csv(sample_path, index=False)
        print(f"Saved {len(sample)} ratings to {sample_path} for API")

    # For 25M, sample for training so it runs in reasonable time/memory
    if len(ratings_df) > TRAIN_SAMPLE:
        ratings_df = ratings_df.sample(n=TRAIN_SAMPLE, random_state=42)
        print(f"Sampled {TRAIN_SAMPLE} ratings for training")

    X, y, metadata = create_feature_matrix(ratings_df, movies_df, users_df)
    print(f"Feature matrix shape: {X.shape}, Target shape: {y.shape}")

    X.to_csv(f"{output_dir}/features.csv", index=False)
    y.to_csv(f"{output_dir}/target.csv", index=False)
    metadata.to_csv(f"{output_dir}/metadata.csv", index=False)
    with open(f"{output_dir}/feature_names.pkl", "wb") as f:
        pickle.dump(list(X.columns), f)

    print(f"\nProcessed data saved to {output_dir}/")


if __name__ == "__main__":
    main()
