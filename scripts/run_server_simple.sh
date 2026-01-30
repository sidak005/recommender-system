#!/bin/bash
# Simple server runner without reload (no reload loop issues)

# Activate virtual environment if not already activated
if [ -z "$VIRTUAL_ENV" ]; then
    source venv/bin/activate
fi

# Run uvicorn without reload to avoid watching venv/
uvicorn api.main:app --host 0.0.0.0 --port 8000
