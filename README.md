# Movie Recommendation System on AWS

A production-ready movie recommender built with **XGBoost** on **MovieLens 25M**, deployed on AWS. 
Enter a movie name → get similar movies (by genre and year), or get personalized recommendations for a user. 

- **Try it (enter a movie, get similar):**  
  **[https://zomj4mzusd.execute-api.us-east-1.amazonaws.com/prod/try]**  
  Type e.g. Iron Man or Avengers and click “Get similar movies”


### Other: recommendations for a user (by user ID)

Replace `{user_id}` with a number (e.g. `1`–`943` for MovieLens). Use `top_k` for how many (default 10).

```bash
curl "https://zomj4mzusd.execute-api.us-east-1.amazonaws.com/prod/recommend/1?top_k=5"
```

## Features

- **Dual recommender flow:** (1) Similar movies — enter a title, get similar titles; (2) Personalized — recommend by user ID using predicted ratings
- **XGBoost model** trained on a 2M sample of MovieLens 25M; interpretable feature importance (user/movie aggregates, genres, year)
- **Custom feature engineering:** user/movie rating stats, genre one-hots, year, interaction features
- **Serverless API:** FastAPI on AWS Lambda + API Gateway; “try it” page at `/try`, Swagger at `/docs`
- **AWS:** S3 (data + model), DynamoDB (ratings), CloudWatch


## Model Performance (MovieLens 25M, 2M sample)

| Metric        | Validation | Test   |
|---------------|------------|--------|
| **RMSE**      | 0.8169     | **0.8165** |
| **MAE**       | 0.6171     | **0.6159** |
| Precision@10  | 1.00       | 1.00  |
| Recall@10     | 0.0001     | 0.0001 |

**Model used:** **XGBoost** (gradient-boosted trees) for **rating prediction** (regression). 
The API uses it for:
(1) personalized recommendations (predict rating for user–movie pairs, rank by score)
(2) similar movies (content-based: genre + year similarity; no XGBoost there though)

**Why XGBoost and not other models?**

**Linear / Ridge regression** - Too simple; underfits. Tree-based models capture non-linear interactions
**Random Forest** - XGBoost typically gives better accuracy with similar tuning
**KNN / item-based CF** Doesn’t scale well to mulitple movies and users. Also hard to add side features.
