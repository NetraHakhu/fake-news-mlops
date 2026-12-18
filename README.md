# Fake News Detector: an end-to-end MLOps pipeline

[![CI](https://github.com/NetraHakhu/fake-news-mlops/actions/workflows/ci.yaml/badge.svg)](https://github.com/NetraHakhu/fake-news-mlops/actions/workflows/ci.yaml)
[![CD](https://github.com/NetraHakhu/fake-news-mlops/actions/workflows/cd.yaml/badge.svg)](https://github.com/NetraHakhu/fake-news-mlops/actions/workflows/cd.yaml)

A text classifier that labels news articles as likely **real** or likely **fake**, wrapped in a production-style MLOps workflow: versioned data and pipeline, experiment tracking, automated retraining and deployment, and live monitoring with drift detection.

**Live demo:** https://fake-news-detector-7obk.onrender.com
(Hosted on Render's free tier. The service sleeps after 15 minutes of inactivity, so the first request can take about a minute.)

> The point of this project is the pipeline around the model. The model itself is deliberately simple (TF-IDF + Logistic Regression).

![Detector UI](docs/images/ui.png)

## Highlights

- **Reproducible pipeline** with DVC (`prepare` → `train`), parameters in `params.yaml`
- **Experiment tracking** with MLflow, and tuning runs compared with `dvc exp show`
- **FastAPI** service: `/predict`, `/health`, `/metrics`, plus a web UI
- **Docker**: multi-stage build, non-root user, health check, pinned dependencies
- **Docker Compose** stack: API, MLflow, Prometheus, Grafana
- **CI** (GitHub Actions): lint with Ruff, tests with pytest
- **CD** (GitHub Actions): download data, retrain, **F1 quality gate**, build and push image to Docker Hub, trigger Render deploy
- **Monitoring**: request rate, latency, prediction mix, confidence, and an **input drift score** with Prometheus alert rules
## Live news

The page also shows live news, so the detector sits next to real headlines:

- **Headlines ticker:** a running bar of the latest headlines from public newspaper RSS feeds (BBC, The Hindu, The Indian Express, NDTV, The Guardian, Al Jazeera).
- **`GET /headlines`:** a FastAPI endpoint that fetches the feeds, keeps only the title, a short summary and a link to the original story, and caches the result for 10 minutes. Broken feeds are skipped, so one failing source never breaks the page.
- **News TV panel:** official live streams from YouTube, loaded only after a channel is chosen.
- **Latest updates:** a side list of recent stories from the same feeds.

The headlines are shown as published and are not checked by the detector. The model was trained on older US news, so it is a style signal and not a fact-checker.
## Architecture

### Delivery pipeline

```mermaid
flowchart LR
    A["git push to main"] --> B["CI: Ruff + pytest"]
    A --> C["CD: download dataset<br/>dvc repro (retrain)<br/>F1 quality gate"]
    C --> D["Docker Hub<br/>netra15/fake-news-api"]
    D --> E["Render<br/>live API"]
```

### Local stack (Docker Compose)

```mermaid
flowchart LR
    U["Browser / send_traffic.py"] --> API["FastAPI<br/>:8000"]
    API -->|"/metrics"| P["Prometheus<br/>:9090"]
    P --> G["Grafana<br/>:3000"]
    P --> AL["Alert rules"]
    M["MLflow UI<br/>:5000"]
```

## Results

Held-out test set: 20% stratified split, seed 42.

| Run | C | max_features | ngram range | Accuracy | F1 |
|---|---|---|---|---|---|
| Baseline | 1 | 20000 | 1-2 | 0.9858 | 0.9870 |
| Lower regularisation | 0.1 | 20000 | 1-2 | 0.9715 | 0.9740 |
| Higher C | 10 | 20000 | 1-2 | 0.9900 | 0.9908 |
| **Selected** | **10** | **5000** | **1-2** | **0.9909** | **0.9916** |
| Unigrams only | 10 | 5000 | 1 | 0.9893 | 0.9901 |

The runs were applied one after another with `dvc exp run`, so each run inherited the previous run's parameters. Read the table as a tuning sequence rather than isolated ablations. The gaps between the top runs are about 0.1 percentage points, which is within what a single train/test split can show.

![Experiments](docs/images/dvc-exp-show.png)
![MLflow comparison](docs/images/mlflow-compare.png)

### Data leakage handled

In this dataset almost every real article starts with a `(Reuters)` dateline, and the fake articles almost never do. A model can reach very high accuracy by learning that tag alone. The `prepare` stage strips it, and the `subject` column (whose values differ completely between the two classes) is not used as a feature. As a result the reported score is lower, but more honest, than a naive baseline.

## Monitoring and drift detection

The API exposes Prometheus metrics at `/metrics`:

| Metric | Meaning |
|---|---|
| `http_requests_total`, request duration histograms | Request rate and latency |
| `fakenews_predictions_total{label}` | Predictions served, by label |
| `fakenews_prediction_confidence` | Distribution of model confidence |
| `fakenews_input_words` | Distribution of request length |
| `fakenews_drift_score` | Input drift score (1.0 = alert threshold) |

**How the drift score works.** During training, the pipeline saves reference statistics of the training articles (average length, spread of length, and the share of words found in the model's vocabulary) to `models/reference.json`. The API compares a rolling window of the last 100 requests with those statistics:

- *length shift*: how far the average request length moved, measured in training standard deviations
- *coverage drop*: how much the share of known vocabulary fell

The score is the larger of the two signals, each scaled so that 1.0 is the alert level. The thresholds are starting values and should be tuned on real traffic.

**Alert rules** (`monitoring/alerts.yml`): `HighInputDrift`, `HighLatencyP95`, `ApiDown`. They are evaluated by Prometheus and visible at `http://localhost:9090/alerts`. Notifications (Slack, email) would need Alertmanager, which is listed under future work.

Demo traffic generator:

```bash
python send_traffic.py normal   # long articles from the training data: drift stays low
python send_traffic.py drift    # short snippets: drift rises and the alert fires
```

![Grafana dashboard](docs/images/grafana-dashboard.png)
![Prometheus alert](docs/images/prometheus-alert.png)

## CI/CD

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yaml` | every push and pull request | installs dependencies, runs Ruff, runs pytest |
| `cd.yaml` | changes to `src/`, `app/`, `params.yaml`, `dvc.yaml`, `Dockerfile`, requirements or the workflow itself | downloads the dataset from a GitHub Release, runs `dvc repro`, fails if F1 is below 0.97, builds and pushes the image to Docker Hub, calls a Render deploy hook |

Secrets used: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `RENDER_DEPLOY_HOOK`.

![GitHub Actions](docs/images/actions.png)

## Getting started

### Run the published image

```bash
docker run -p 8000:8000 netra15/fake-news-api:latest
```

Open http://localhost:8000.

### Run everything locally

Requirements: Python 3.13+, Docker Desktop.

```bash
git clone https://github.com/NetraHakhu/fake-news-mlops.git
cd fake-news-mlops
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Download the Kaggle "Real and Fake News" dataset and place `Fake.csv` and `True.csv` in `data/`, then train:

```bash
python -m src.prepare
python -m src.train
```

Start the API only:

```bash
uvicorn app.main:app --reload
```

Or start the full stack:

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Detector UI and API docs | http://localhost:8000 and http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana (login `admin` / `admin`) | http://localhost:3000 |

Run the checks:

```bash
pytest
ruff check app src tests
```

## Project structure

```
.
├── app/                    # FastAPI service
│   ├── main.py             # endpoints and Prometheus metrics
│   ├── drift.py            # drift monitor
│   └── static/index.html   # web UI
├── src/
│   ├── prepare.py          # DVC stage 1: clean data
│   └── train.py            # DVC stage 2: train, log to MLflow, write metrics
├── tests/                  # pytest
├── monitoring/             # Prometheus config, alert rules, Grafana provisioning
├── .github/workflows/      # ci.yaml, cd.yaml
├── dvc.yaml                # pipeline definition
├── params.yaml             # training parameters
├── Dockerfile              # multi-stage, non-root
├── docker-compose.yml      # api, mlflow, prometheus, grafana
└── send_traffic.py         # demo traffic generator
```

## Limitations

- The model learns **writing style**, not facts. It is not a fact-checker, and a verdict should not be treated as evidence that an article is true or false.
- The dataset is limited to a particular period and mostly US political news. Scores will not carry over to other sources or topics without new data.
- The drift score is a simple heuristic based on length and vocabulary, and does not detect concept drift in the labels.
- The live demo runs on a free instance with cold starts. Prometheus and Grafana run in the local Docker Compose stack, not on the hosted instance.

## Future improvements

- Alertmanager notifications to Slack or email
- A proper DVC remote (object storage) instead of a GitHub Release for the dataset
- Automatic retraining when new data arrives, not only when code or parameters change
- Model registry with promotion rules, and canary or blue-green releases
- Kubernetes manifests (Helm) and infrastructure as code (Terraform)

## Tech stack

Python, scikit-learn, FastAPI, DVC, MLflow, Docker, Docker Compose, GitHub Actions, Prometheus, Grafana, Render.
