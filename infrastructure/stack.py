from aws_cdk import (
    Stack,
    Duration,
    CfnOutput,
    aws_s3 as s3,
    aws_lambda as _lambda,
    aws_apigateway as apigateway,
    aws_dynamodb as dynamodb,
    aws_iam as iam,
    aws_ecr_assets as ecr_assets,
    RemovalPolicy,
)
from constructs import Construct


# CDK Stack for movie recommendation infrastructure
class MovieRecommendationStack(Stack):

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # S3 Bucket for models and data
        model_bucket = s3.Bucket(
            self,
            "ModelBucket",
            bucket_name=f"movie-recommendation-models-{self.account}",
            removal_policy=RemovalPolicy.DESTROY,  # For development only
            auto_delete_objects=True,
        )

        # DynamoDB Table for user ratings
        ratings_table = dynamodb.Table(
            self,
            "RatingsTable",
            table_name="movie-ratings",
            partition_key=dynamodb.Attribute(
                name="user_id", type=dynamodb.AttributeType.NUMBER
            ),
            sort_key=dynamodb.Attribute(
                name="movie_id", type=dynamodb.AttributeType.NUMBER
            ),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # Lambda from container image (use: ./scripts/prepare_docker_context.sh first)
        # platform + x86_64 base image avoid InvalidEntrypoint (M1/M2 build arm64 otherwise)
        api_function = _lambda.DockerImageFunction(
            self,
            "RecommendationAPI",
            code=_lambda.DockerImageCode.from_image_asset(
                "docker_context",
                platform=ecr_assets.Platform.LINUX_AMD64,
                cmd=["handler.handler"],
            ),
            architecture=_lambda.Architecture.X86_64,
            environment={
                "MODEL_S3_BUCKET": model_bucket.bucket_name,
                "MODEL_PATH": "/tmp/xgboost_model.pkl",
                "RATINGS_TABLE": ratings_table.table_name,
                "DATA_DIR": "/tmp/data",
            },
            timeout=Duration.seconds(60),
            memory_size=3008,
        )

        # Grant permissions
        model_bucket.grant_read(api_function)
        ratings_table.grant_read_write_data(api_function)

        # API Gateway (deploy_options: no caching so curl always hits Lambda → logs)
        api = apigateway.LambdaRestApi(
            self,
            "RecommendationAPIEndpoint",
            handler=api_function,
            rest_api_name="MovieRecommendationAPI",
            description="API for movie recommendations using XGBoost",
            deploy_options=apigateway.StageOptions(
                caching_enabled=False,
            ),
        )

        # Outputs
        CfnOutput(
            self,
            "ApiUrl",
            value=api.url,
            description="API Gateway endpoint URL",
        )

        CfnOutput(
            self,
            "ModelBucketName",
            value=model_bucket.bucket_name,
            description="S3 bucket for storing models",
        )
