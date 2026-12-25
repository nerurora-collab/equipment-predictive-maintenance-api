# Predictive Maintenance API

[![Python](https://shields.io/badge/Python-3.14+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://tiangolo.com)
[![LightGBM](https://shields.io/badge/LightGBM-02569B?style=for-the-badge&logo=databricks&logoColor=white)](https://readthedocs.io)
[![uv](https://shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=astral&logoColor=white)](https://astral.sh)

## 1. Overview & Motivation

Working as a technician repairing medical equipment has shown me firsthand how critical timing is. Unplanned equipment downtime is not just costly—in critical environments, it can directly impact patient safety and save lives. Having a reliable predictive window before an equipment malfunction occurs allows teams to schedule maintenance proactively rather than reacting to failures.

In this project, I aim to upgrade traditional maintenance workflows by providing an accessible, production-ready **REST API** that can be easily integrated into existing monitoring systems.

* **Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset (10,000 synthetic telemetry records reflecting real-world milling machine conditions: air/process temperature, rotational speed, torque, and tool wear).
* **Core Challenge:** Severe class imbalance (**~3.4% failure rate**). Standard accuracy metrics are misleading here; the pipeline is engineered to minimize **false negatives** (missed failures) while keeping **false alarms** manageable for maintenance teams.

---

## 2. System Architecture

The system separates offline model experimentation and training from low-latency online inference and fail-open audit logging:

![System Architecture Diagram](./assets/system_arc.svg)

---

## 3. Tech Stack & Key Design Decisions

* **LightGBM & Scikit-Learn:** Chosen for high performance on tabular telemetry data, native handling of feature interactions, and clean pipeline serialization via `.joblib` to prevent training-serving skew.
* **PR-AUC & F2-Score Optimization:** Prioritized over ROC-AUC and Accuracy due to the ~3.4% failure imbalance. **F2-Score** weights recall higher than precision, reflecting the real-world asymmetry where missing a critical failure costs far more than an unnecessary inspection.
* **FastAPI & Pydantic V2:** Provides asynchronous serving with threadpool-offloaded CPU inference, strict physical boundary validation (e.g., rejecting physically impossible sensor readings like negative Kelvin temperatures or negative RPMs before inference), and `X-Request-ID` correlation headers.
* **Async SQLAlchemy 2.0 & `aiosqlite`:** Database-agnostic async ORM repository layer (`PredictionRepository`) used to persist validated sensor payloads, model version, probability scores, risk tiers, and inference latency (`latency_ms`) with fail-open resilience so database outages never block live equipment predictions.
* **uv, pytest & Docker:** Ensures deterministic dependency resolution, isolated async/sync unit and integration testing, and reproducible containerized deployment.

---

## 4. Model Performance & Threshold Trade-offs

> **Evaluation Protocol:** Models were trained on a stratified 60% split (`n=6,000`), tuned for maximum **F2-Score** on a 20% validation split (`n=2,000`), and evaluated once on a locked 20% holdout test set (`n=2,000`, `3.40%` positive failure rate).

| Model | PR-AUC | Recall | Precision | F2-Score | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (Logistic Regression)** | `0.4808` | `0.6471` | `0.2821` | `0.5140` | Linear baseline with `class_weight="balanced"` (optimal threshold = `0.7499`) |
| **Final Model (LightGBM)** | **`0.8665`** | **`0.8382`** | **`0.8507`** | **`0.8407`** | Gradient boosting + domain physics features + F2 threshold tuning (`0.2973`) |

---

## 5. API Endpoints & Local Setup

### Core Endpoints

* `GET /health` — Readiness check verifying that the serialized ML artifact is loaded in application state.
* `POST /predict` — Validates sensor telemetry, runs inference, returns probability, binary decision, risk tier, and `X-Request-ID`, and asynchronously persists the audit record.
* `GET /predictions` — Paginated audit history (`limit`, `offset`) ordered newest-first, returning stored inputs, model outputs, timestamps, and inference latency (`latency_ms`).

### Folder Tree

![Project Structure Diagram](./assets/project_tree.svg)

### Local Setup Instructions

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/nerurora-collab/equipment-predictive-maintenance-api
   cd equipment-predictive-maintenance-api
   uv sync
   ```

2. **Train the model & generate the artifact:**
   ```bash
   uv run python -m predictive_maintenance.ml.train
   ```

3. **Launch the FastAPI server:**
   ```bash
   uv run uvicorn predictive_maintenance.api.routes:app --reload
   ```
   > Interactive Swagger docs are available at `http://127.0.0` and health status at `http://127.0.0`.

4. **Run the test suite:**
   ```bash
   uv run pytest
   ```
   > *(Docker build and run instructions will be added in Milestone 6.)*

---

## 6. Project Roadmap

- [x] **Milestone 0:** Repository initialization, `.gitignore`, and `uv` environment setup
- [x] **Milestone 1:** Exploratory Data Analysis (EDA) & domain feature engineering (e.g., power, temperature differential)
- [x] **Milestone 2:** Training pipeline, baseline vs. LightGBM evaluation, and threshold tuning
- [x] **Milestone 3:** FastAPI inference service & Pydantic V2 sensor boundary validation
- [x] **Milestone 4:** Comprehensive `pytest` unit & integration test suite (`tests/unit/` & `tests/integration/`)
- [x] **Milestone 5:** Async SQLAlchemy 2.0 audit logging (`POST /predict` fail-open persistence & paginated `GET /predictions`)
- [ ] **Milestone 6:** GitHub Actions CI & Docker containerization

