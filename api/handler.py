# Lambda handler: FastAPI + Mangum. Lazy-load to avoid init timeout.
print("[TRACE] handler module loaded")

_handler = None


def handler(event, context):
    global _handler
    if _handler is None:
        from api.main import app
        from mangum import Mangum
        _handler = Mangum(app, lifespan="off", api_gateway_base_path="/prod")

    # /prod (no trailing slash) -> /prod/ so Mangum strips to "/" instead of ""
    if isinstance(event, dict) and event.get("path") == "/prod":
        event = {**event, "path": "/prod/"}
        rc = event.get("requestContext")
        if isinstance(rc, dict):
            event = {**event, "requestContext": {**rc, "path": "/prod/"}}

    return _handler(event, context)
