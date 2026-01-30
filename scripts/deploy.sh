#!/bin/bash

set -e

echo "Deploying to AWS"

if ! aws sts get-caller-identity &> /dev/null; then
    echo "Error: AWS CLI not configured. Please run 'aws configure'"
    exit 1
fi

if ! command -v cdk &> /dev/null; then
    echo "Installing AWS CDK."
    npm install -g aws-cdk
fi

echo "Installing Python dependencies."
pip install -r requirements.txt

echo "Downloading MovieLens data."
python scripts/download_data.py

echo "Processing data."
python scripts/process_data.py

########################################################

# Train model
echo "Training XGBoost model."
python scripts/train_model.py

# Upload model to S3
BUCKET_NAME=$(aws s3 ls | grep movie-recommendation-models | awk '{print $3}' | head -1)

if [ -z "$BUCKET_NAME" ]; then
    echo "S3 bucket not found. Deploying infrastructure first."
    cd infrastructure
    pip install -r requirements.txt
    cdk bootstrap
    cdk deploy --require-approval never
    cd 
    
    # Get bucket name from stack output
    BUCKET_NAME=$(aws cloudformation describe-stacks \
        --stack-name MovieRecommendationStack \
        --query 'Stacks[0].Outputs[?OutputKey==`ModelBucketName`].OutputValue' \
        --output text)
fi

echo "Uploading model to S3 bucket: $BUCKET_NAME"
aws s3 cp models/xgboost_model.pkl s3://$BUCKET_NAME/models/
aws s3 cp models/feature_names.pkl s3://$BUCKET_NAME/models/
aws s3 cp models/metadata.pkl s3://$BUCKET_NAME/models/

echo "Deployment done"
