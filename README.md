# SentinelGuard

A banking fraud detection project built from the SentinelGuard brief. The FastAPI service scores individual transactions, routes suspicious transactions to review, and explains the decision with Tree SHAP. The Streamlit workspace supports transaction scoring, a recent review queue, analyst outcomes, drift alerts, and held-out evaluation.

## Run on Windows

Install Python 3.11, extract the project, and open PowerShell in the extracted `SentinelGuard` folder. A trained model and its evaluation are included.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn sentinel.api:app --host 127.0.0.1 --port 8000
```

Open a second PowerShell window in the same folder and start Streamlit.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address=127.0.0.1
```

Open the [analyst dashboard](http://127.0.0.1:8501) or the [interactive API documentation](http://127.0.0.1:8000/docs). On macOS or Linux, use `./.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

## Try the demo

1. In **Score transaction**, submit the routine payment and high-risk transfer examples. Compare the decision and SHAP bars.
2. In **Review & monitoring**, record a confirmed outcome using its scoring ID. Use the ID from the scoring tab to record a legitimate outcome for a cleared transaction.
3. In **Model evaluation**, inspect recall, the false-positive rate, and the baseline comparison.
4. To populate the monitoring view and measure latency, run `python -m sentinel.demo` with the project environment's Python while the FastAPI server is running. This submits and labels 250 synthetic transactions, including 10 warm-up requests. Refresh the monitoring view afterward.

## Data and training

The included model used 80,000 synthetic transactions, with a fraud rate under 1%. The generator produces routine and suspicious profiles, including some suspicious-looking legitimate traffic and fraud with routine-looking features. Real-world performance requires a representative labeled test set. The reported local latency uses sequential warm requests with explanations enabled.

| Held-out metric | Result | Brief target |
| --- | ---: | ---: |
| Fraud recall | 90.91% (90 of 99 fraud cases) | Above 80% |
| False-positive rate | 0.29% (35 of 11,901 legitimate transactions) | Below 5% |
| Precision | 72.00% | |

See [model evaluation](artifacts/metadata.json) for the confusion matrix and baseline comparison, and [latency results](artifacts/benchmark.json) for the 240-request local benchmark.

Use the project environment's Python for the following commands.

```text
python -m sentinel.synthetic --output data/transactions.csv
python -m sentinel.training --output artifacts/candidate
python -m sentinel.training --csv data/transactions.csv --output artifacts/candidate
python -m unittest discover -s tests -v
```

The training commands are alternatives. The first trains directly from the generator. The second reads a labeled CSV. Review a candidate's `metadata.json` before serving it. To serve a candidate from PowerShell, set `$env:MODEL_DIR = "artifacts/candidate"` and restart the API from the project folder.

| Field | Format |
| --- | --- |
| `amount` | Value in INR, greater than zero and at most 10,000,000 |
| `timestamp` | ISO 8601 with an offset, for example `2025-01-01T08:00:00Z` |
| `transaction_type` | `card`, `transfer`, or `withdrawal` |
| `merchant_category` | `grocery`, `retail`, `travel`, `digital`, `services`, or `other` |
| `country` | Uppercase two-letter country code. Less common codes fall into one model category. |
| `device_risk`, `ip_risk` | Upstream risk values between 0 and 1 |
| `is_fraud` | Training CSV only. Use `1` for confirmed fraud and `0` for legitimate. |

Training sorts by transaction time and reserves 60% for training and tuning, 10% for probability calibration, 15% for threshold selection, and the final 15% for testing. A time-series grid search tunes class-weighted XGBoost. Logistic regression and random forest use SMOTENC on training data for the categorical inputs. An Isolation Forest benchmark uses legitimate training rows and reports its average precision separately.

Threshold selection minimizes the estimated cost on the threshold-validation split while targeting recall above 80% and a false-positive rate below 5%. If no threshold meets both constraints, it selects the lowest-cost validation threshold and records that the targets could not be met. The default costs are 50 per missed fraud and 1 per false alert, in relative cost units. Change them with `--missed-cost` and `--review-cost`. The final split is held back from threshold selection.

The response includes a calibrated risk score, a decision, the threshold, a model version, and signed Tree SHAP contributions. Contributions add to the raw XGBoost margin before calibration. The score and contributing features support analyst judgment. [XGBoost prediction documentation](https://xgboost.readthedocs.io/en/stable/prediction.html)

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Scoring readiness and model version |
| `POST /score` | Risk score, decision, explanation, and scoring ID. Use `?explain=false` for a score without SHAP. |
| `PUT /outcomes/{scoring_id}` | Record or correct a confirmed outcome with `{"is_fraud": true}` or `{"is_fraud": false}`. |
| `GET /monitor` | Recent alerts, label-based performance, and input drift |
| `GET /evaluation` | Held-out evaluation and baseline comparison |
| `GET /metrics` | Prometheus scrape endpoint |

The API retains a rolling window of up to 2,000 scores in memory. Use one API worker for the demo so all scores and outcomes share the same window. The window resets on restart. Population Stability Index (PSI) compares amount, device risk, and IP risk against training distributions once at least 200 scores are available. A PSI of 0.25 or higher raises a drift alert. Recall and false-positive rate require observed labels from their respective classes. Reviewing only flagged transactions can bias both estimates.

## Docker, monitoring, and AWS

With Docker Compose installed, set a local Grafana password and start the stack.

```powershell
$env:GRAFANA_ADMIN_PASSWORD = Read-Host "Choose a local Grafana password"
docker compose up --build
```

Use the [dashboard](http://127.0.0.1:8501), [Prometheus alerts](http://127.0.0.1:9090/alerts), or [Grafana](http://127.0.0.1:3000). Sign in to Grafana as `admin` with the password you set, then open **SentinelGuard / Scoring and model health**. Prometheus evaluates alerts for high inference latency, drift, low labeled recall, and high labeled false-positive rates. Alert state is visible in Prometheus, and the Streamlit review view displays drift and transaction alerts. [Grafana provisioning documentation](https://grafana.com/tutorials/provision-dashboards-and-data-sources/)

On an EC2 Linux instance with Docker Compose, copy the project and use the same Compose file. All ports bind to instance loopback. Forward the dashboard and Grafana through SSH with `ssh -L 8501:127.0.0.1:8501 -L 3000:127.0.0.1:3000 user@instance-address`. EC2, disk, and data transfer eligibility depend on your AWS account and Region.

The optional Lambda path exposes IAM-authenticated `POST /score` through API Gateway and reads the model from two exact S3 object keys. Use a private bucket in your AWS environment. Replace `YOUR_MODEL_BUCKET` in these commands, and upload each new release under a new prefix. Run the commands from the project root with Docker, the AWS CLI, and SAM CLI installed.

```text
aws s3 cp artifacts/model.ubj s3://YOUR_MODEL_BUCKET/sentinelguard/v1/model.ubj
aws s3 cp artifacts/metadata.json s3://YOUR_MODEL_BUCKET/sentinelguard/v1/metadata.json
sam build
sam deploy --guided --parameter-overrides ModelBucket=YOUR_MODEL_BUCKET ModelPrefix=sentinelguard/v1
```

Send SigV4-signed requests to the resulting `ScoreEndpoint` using an identity with `execute-api:Invoke`. The Lambda route is stateless and loads the model for each new execution environment. AWS provisioning and cold-start latency require verification in the target account. [AWS SAM HTTP API reference](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/sam-property-function-httpapi.html) · [AWS Lambda container image documentation](https://docs.aws.amazon.com/lambda/latest/dg/images-create.html)

## Project scope

This is a local prototype with optional cloud deployment files. It uses synthetic data and relative review costs. Its explanations are demonstration artifacts for analyst review. A banking rollout would need representative data, access controls, durable audit and outcome storage, live load testing, and its own regulatory review.

The brief's GNN, autoencoder, Evidently integration, federated learning, cheque imaging, multi-agent analysis, and online learning are future extensions. This version uses PSI and labeled performance for drift monitoring and a separate training command for model updates.
