# Resume bullets for this project

Copy-paste these (or shorten) into your resume. Stats are from the current setup: MovieLens 25M, 2M training sample, test RMSE 0.82.

---

1. **Built a movie recommendation system** using XGBoost on MovieLens 25M (~25M ratings, 62K movies), with custom feature engineering (user/movie aggregates, genres, year), achieving **RMSE 0.82** and **MAE 0.62** on a 2M-sample test set.

2. **Deployed an end-to-end ML pipeline on AWS**: S3 for model and data storage, Lambda (container image) + API Gateway for a serverless REST API (similar movies + personalized recommendations), DynamoDB for user ratings; infrastructure defined with AWS CDK.

3. **Designed dual recommender flow**: (1) similar movies (content-based, genre + year) and (2) personalized recommendations (XGBoost rating prediction); exposed via FastAPI with a public “try it” page and Swagger docs.

4. **Chose and justified XGBoost** over matrix factorization, neural CF, and Random Forest for interpretable feature importance, fast training on 2M rows, and CPU-only inference in Lambda; top drivers: user_avg_rating (44%) and movie_avg_rating (27%).
