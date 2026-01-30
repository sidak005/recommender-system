#  Lambda handler for FastAPI application.
# Uses Mangum to adapt FastAPI to AWS Lambda.

from mangum import Mangum
from api.main import app

# Create the Lambda handler (api_gateway_base_path strips /prod so "/prod/" -> "/")
handler = Mangum(app, lifespan="off", api_gateway_base_path="/prod")
