import aws_cdk as cdk
from stack import MovieRecommendationStack

app = cdk.App()
MovieRecommendationStack(
    app,
    "MovieRecommendationStack",
    env=cdk.Environment(
        account=app.node.try_get_context("account"),
        region=app.node.try_get_context("region") or "us-east-1"
    )
)
app.synth()
