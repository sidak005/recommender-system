#!/bin/bash
# Run the FastAPI server without watching venv directory

# Activate virtual environment if not already activated
if [ -z "$VIRTUAL_ENV" ]; then
    source venv/bin/activate
fi

# Run uvicorn with reload, but only watch api and src directories
# This prevents watching venv/ which causes reload loops
uvicorn api.main:app \
    --reload \
    --reload-dir api \
    --reload-dir src \
    --host 0.0.0.0 \
    --port 8000
