#!/bin/bash
# Copy api and src into docker_context so CDK doesn't copy entire repo (avoids ENAMETOOLONG)
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DC="$ROOT/infrastructure/docker_context"
rm -rf "$DC/api" "$DC/src"
mkdir -p "$DC/api" "$DC/src"
cp "$ROOT/api/main.py" "$ROOT/api/models.py" "$ROOT/api/__init__.py" "$ROOT/api/requirements.txt" "$ROOT/api/handler.py" "$ROOT/api/try_page.html" "$DC/api/"
cp "$ROOT/src/"*.py "$DC/src/"
cp "$ROOT/src/__init__.py" "$DC/src/" 2>/dev/null || true
# Ensure Dockerfile exists (copy from repo)
if [ -f "$ROOT/Dockerfile.lambda" ]; then
  cp "$ROOT/Dockerfile.lambda" "$DC/Dockerfile"
elif [ -f "$ROOT/infrastructure/docker_context/Dockerfile" ]; then
  cp "$ROOT/infrastructure/docker_context/Dockerfile" "$DC/Dockerfile"
else
  cat > "$DC/Dockerfile" << 'DOCKERFILE'
FROM public.ecr.aws/lambda/python:3.11
COPY api/requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt
COPY api/main.py api/models.py api/__init__.py ${LAMBDA_TASK_ROOT}/api/
COPY api/handler.py ${LAMBDA_TASK_ROOT}/
COPY src/ ${LAMBDA_TASK_ROOT}/src/
CMD ["handler.handler"]
DOCKERFILE
fi
echo "docker_context ready at $DC"
