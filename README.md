# Atlas-MLOps: Enterprise Credit Default Prediction Platform

An end-to-end self-healing production MLOps pipeline designed to ingest consumer credit data, execute continuous hyperparameter optimization tracking, serve predictions through a containerized microservice API, and handle automated feedback retraining via real-time statistical drift telemetry.

## System Architecture

```text
               +------------------------------------------+
               |          PostgreSQL Database             |
               +-------------------+----------------------+
                                   | (Atomic Data Fetch)
                                   v
               +-------------------+----------------------+
               |     Tuning Engine (`train.py`)           | ---> Logs to Weights & Biases
               +-------------------+----------------------+
                                   | (Saves Champion Pipeline)
                                   v
               +-------------------+----------------------+
               |    Model Artifact (`.joblib` Pipe)       |
               +-------------------+----------------------+
                                   | (Pytest Quality Gate)
                                   v
+------------------+   Builds   +--+----------------------+
|  Dockerfile Config +---------> | FastAPI Apps (Docker)  | <--- Listens on Port 8000
+------------------+            +--+----------------------+
                                   | (Predict Payloads)
                                   v
               +-------------------+----------------------+
               | Telemetry Monitoring (`monitor.py`)       | ---> Saves `data_drift_report.html`
               +-------------------+----------------------+
                                   | 
                                   +---> [Drift > 20%] ---> Auto-Triggers `train.py` Loop (Self-Heal)
```

## Platform Core Components

* **Database Layer (PostgreSQL)**: Ingests raw credit default feature indices and manages state isolation using connection mapping securely read from environment vectors (.env).
* **Optimization Brain (train.py)**: Runs an automated 27-combination hyperparameter evaluation grid search across XGBoost classifiers using Scikit-Learn Pipelines to prevent data leakage. Logs performance matrices simultaneously to Weights & Biases.
* **Robust Serving Layer (app.py)**: Uses FastAPI backed by dynamic schema checking (model.feature_names_in_) to auto-align incoming deployment payload structures without service degradation.
* **Self-Healing Feedback Loop (monitor.py)**: Leverages Evidently AI data drift presets to calculate real-time feature divergence. Programmatically launches the optimization tuning loop to retrain the architecture if drift scales past 20%.
* **Containerized Portability (Dockerfile)**: Packs system compilers, specific wheel extensions (libpq-dev), and dependencies onto Python slim layers for immediate execution on cloud clusters.

## Local Development & Execution

### 1. Environmental Instantiation
Configure your local environment variables within a .env file at the root directory:

```bash
DB_HOST=localhost
DB_PORT=5432
DB_NAME=postgres
DB_USER=postgres
DB_PASSWORD=your_secure_password
```

### 2. Run Continuous Drift Monitoring & Self-Healing
To execute the production telemetry checking engine:

```bash
python monitor.py
```

If input drift breaches the target boundaries, the script will trigger a nested subprocess call to execute the tuning sweep script immediately.

### 3. Container Deployment via Docker
Build and serve the complete pipeline using container isolation layers:

```bash
# Build the MLOps image
docker build -t atlas-mlops-api:v1 .

# Deploy the container container locally
docker run -d -p 8000:8000 --name atlas-api-container atlas-mlops-api:v1
```

Access interactive OpenAPI specifications and send payload testing targets at http://localhost:8000/docs.
