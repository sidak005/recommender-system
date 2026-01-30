# AWS Services Used

**S3** - Store trained model files (`xgboost_model.pkl`, `feature_names.pkl`, `metadata.pkl`) and MovieLens 25M data (`movies.csv`, `ratings_sample.csv`). Lambda downloads them at cold start. 
**Lambda** - Run the FastAPI app (recommendations + similar movies). Uses a **container image** (Docker). Loads model and data from S3, serves predictions. 
**API Gateway** - Expose Lambda as a public REST API (HTTPS). Handles routing, stage (`/prod`), and proxy integration to Lambda. 
**DynamoDB** - Store user-submitted ratings (table `movie-ratings`: `user_id`, `movie_id`, `rating`, `timestamp`). Pay-per-request billing. 
**ECR** - Store the Lambda **container image**. CDK builds the image and pushes it to ECR; Lambda runs that image. 
**IAM** - Roles and permissions: Lambda execution role, and policies so Lambda can read from S3 and read/write DynamoDB. Created by CDK. 
**CloudWatch** - Lambda logs (stdout/stderr). Lambda automatically sends logs to a log group. 
**CloudFormation** - All resources (S3, Lambda, API Gateway, DynamoDB, IAM) are defined in the stack. 
**AWS CDK** - Infrastructure as code (Python). We use it to define the stack (`infrastructure/stack.py`) and deploy with `cdk deploy`. 


## Flow

1. **User** sends a HTTPS request to API Gateway URL
2. **API Gateway** invokes Lambda with the request
3. **Lambda** (container) → If cold: downloads model + data from S3 to `/tmp`, loads into memory. 
- Runs FastAPI (Mangum) and for “similar movies” uses in-memory data. 
- For “recommend” uses XGBoost; for “rate” writes to DynamoDB
4. **Lambda** → Returns JSON to API Gateway → User
5. **Logs** → Lambda logs go to CloudWatch automatically
