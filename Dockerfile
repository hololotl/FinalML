FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --timeout 15 pip==26.3 \
    && python -m pip install --timeout 15 --resume-retries 12 -r requirements.txt

COPY main.py .
COPY pipeline_service/ pipeline_service/
COPY week_model/ week_model/
COPY courier_model/ courier_model/
RUN test -s week_model/res/week_model_artifact.pkl \
    && test -s courier_model/res/delivery_duration/delivery_duration_by_planning_time_segment.csv \
    && test -s courier_model/res/delivery_duration/delivery_duration_by_planning_hour.csv \
    && install -d -o 1000 -g 1000 /app/pipeline_runs

USER 1000:1000
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "pipeline_service.api:app", "--host", "0.0.0.0", "--port", "8000"]
