# 1. Use an official, lightweight Python runtime as a parent image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Install system dependencies required for compiling certain Python extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy requirements file first to take advantage of Docker's layer caching
COPY requirements.txt .

# 5. Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 6. Copy the rest of the application code and the saved model pipeline artifact
COPY app.py .
COPY xgboost_model.joblib .

# 7. Expose the port that FastAPI will run on
EXPOSE 8000

# 8. Command to run the Uvicorn production server when the container boots up
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
