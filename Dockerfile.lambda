# Lambda container image for movie recommendation API
# Use x86_64 base to avoid InvalidEntrypoint on Lambda (e.g. when building on M1/M2)
FROM public.ecr.aws/lambda/python:3.11-x86_64

# Copy requirements and install (must be Linux-compatible)
COPY api/requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt \
    && pip install --no-cache-dir 'mangum>=0.17'

# Copy application code
COPY api/main.py api/models.py api/__init__.py api/try_page.html ${LAMBDA_TASK_ROOT}/api/
COPY api/handler.py ${LAMBDA_TASK_ROOT}/
COPY src/ ${LAMBDA_TASK_ROOT}/src/

CMD ["handler.handler"]
