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

The system separates offline model experimentation and training from low-latency online inference and audit logging:

![System Architecture Diagram](./assets/system_arc.svg)

---

## 3. Tech Stack & Key Design Decisions

* **LightGBM & Scikit-Learn:** Chosen for high performance on tabular telemetry data, native handling of feature interactions, and clean pipeline serialization via `.joblib` to prevent training-serving skew.
* **PR-AUC & F2-Score Optimization:** Prioritized over ROC-AUC and Accuracy due to the ~3.4% failure imbalance. **F2-Score** weights recall higher than precision, reflecting the real-world asymmetry where missing a critical failure costs far more than an unnecessary inspection.
* **FastAPI & Pydantic V2:** Provides asynchronous, high-throughput serving with strict physical boundary validation (e.g., rejecting physically impossible sensor readings like negative Kelvin temperatures or negative RPMs before inference).
* **SQLAlchemy 2.0 (SQLite / PostgreSQL):** Database-agnostic ORM layer used to persist every prediction request, probability score, and triggered alert for compliance and drift auditing.
* **uv, pytest & Docker:** Ensures deterministic dependency resolution, automated unit/integration testing, and reproducible containerized deployment.

---

## 4. Model Performance & Threshold Trade-offs

> **Note:** Metrics are currently tracked as placeholders during initial pipeline development and will be updated upon completion of **Milestone 2**.

| Model | PR-AUC | Recall | Precision | F2-Score | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (Logistic Regression)** | *In Progress* | *In Progress* | *In Progress* | *In Progress* | Linear baseline with class-weight balancing |
| **Final Model (LightGBM)** | *In Progress* | *In Progress* | *In Progress* | *In Progress* | Tuned gradient boosting + custom decision threshold |

---

## 5. Repository Structure & Local Setup

### Folder Tree

![Project Structure Diagram](./assets/project_tree.svg)

### Local Setup Instructions

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/nerurora-collab/equpment-predictive-maintenance-api
   cd predictive-maintenance-api
   uv sync
   ```

2. **Train the model & generate the artifact:**
   ```bash
   uv run python -m src.ml.train
   ```

3. **Launch the FastAPI server:**
   ```bash
   uv run uvicorn src.api.main:app --reload
   ```
   > Interactive API documentation will be available.

4. **Run the test suite:**
   ```bash
   uv run pytest
   ```
   > *(Docker build and run instructions will be added in Milestone 5.)*

---

## 6. Project Roadmap

- [x] **Milestone 0:** Repository initialization, `.gitignore`, and `uv` environment setup
- [ ] **Milestone 1:** Exploratory Data Analysis (EDA) & domain feature engineering (e.g., power, temperature differential)
- [ ] **Milestone 2:** Training pipeline, baseline vs. LightGBM evaluation, and threshold tuning
- [ ] **Milestone 3:** FastAPI inference service & Pydantic V2 sensor boundary validation
- [ ] **Milestone 4:** SQLAlchemy 2.0 audit logging for predictions and maintenance alerts
- [ ] **Milestone 5:** Comprehensive `pytest` suite & Docker containerization

