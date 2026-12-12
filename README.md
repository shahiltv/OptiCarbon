## OptiCarbon | Industrial Carbon Intelligence
# Explainable AI for Industrial Energy Optimization, Carbon Intelligence & Financial Decision Support

OptiCarbon is an AI-powered industrial intelligence platform designed to help manufacturing industries identify operational inefficiencies, understand their root causes, and evaluate opportunities for energy optimization and cost reduction.
The platform combines Machine Learning, Explainable AI, anomaly detection, financial analytics, and What-If simulation to transform industrial operational data into meaningful insights and actionable decisions.
The idea behind OptiCarbon is simple: move beyond monitoring energy consumption and help industries understand where inefficiencies occur, why they happen, and what can be done to improve operational performance.


# Overview

Industrial facilities generate large volumes of operational data, but extracting meaningful insights from that data remains a challenge.
Knowing how much energy a facility consumes or how much carbon it emits is only part of the problem. Industrial decision-makers also need to identify inefficient machines, understand the factors driving excessive consumption, evaluate their financial impact, and explore possible improvements.
OptiCarbon addresses this challenge through an integrated analytical workflow that connects predictive modeling, anomaly detection, emission hotspot identification, explainability, and scenario-based optimization.
Rather than functioning as a conventional monitoring dashboard, the platform focuses on supporting informed operational and financial decisions.

# Key Capabilities

### Predictive Intelligence
- Machine Learning-based prediction of industrial energy consumption and carbon emissions.
- Machine-level and operational data analysis.
- New batch data inference.
- Model evaluation using MAE, RMSE, and R².

### Anomaly Detection
- Identification of unusual energy consumption and emission patterns.
- Statistical threshold-based detection.
- Identification of potentially inefficient operations.

### Emission Hotspot Analysis
- Identification and ranking of major emission contributors.
- High- and medium-priority hotspot classification.
- Prioritization of areas requiring operational attention.

### Explainable AI and Root-Cause Analysis
- SHAP-based feature importance analysis.
- Identification of factors influencing model predictions.
- Operational root-cause investigation.
- More transparent and interpretable analytical results.

### Financial Impact Analysis
- Energy expenditure estimation.
- Carbon-related cost estimation.
- Financial impact assessment of operational inefficiencies.
- Potential savings estimation based on configurable pricing assumptions.

### What-If Simulation and Optimization
- Simulation of alternative operating conditions.
- Evaluation of machine load and temperature adjustments.
- Idle-time and peak-hour optimization analysis.
- Scenario comparison and sensitivity analysis.
- Estimation of potential energy, emission, and financial savings.

## System Architecture
```
flowchart TD
    A[Industrial Operational Data] --> B[Data Integration and Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Predictive ML Models]
    D --> E[Energy and CO2 Prediction]
    B --> F[Anomaly Detection]
    E --> G[Emission Hotspot Identification]
    F --> G
    G --> H[Financial Impact Assessment]
    H --> I[Explainable AI and Root Cause Analysis]
    I --> J[Scenario Optimization]
    J --> K[Actionable Recommendations]
    K --> L[What-If Simulation]
    L --> M[Industrial Intelligence Dashboard]
```

# Core workflow:
Industrial Data → Prediction → Anomaly Detection → Hotspot Identification → Explainability → Financial Analysis → Simulation → Decision Support.

# Project Modules
The platform is organized into 11 functional modules.

| Module | Functionality |
|---|---|
| 01–02 | Data preparation and preprocessing |
| 03 | Energy and carbon emission prediction |
| 04 | New batch processing and inference |
| 05 | Statistical anomaly detection |
| 06 | Emission hotspot identification |
| 07 | Financial impact and savings estimation |
| 08 | Historical trend-based projections |
| 09 | Explainable AI and root-cause analysis |
| 10 | Operational optimization and recommendations |
| 11 | What-If simulation and sensitivity analysis |

# Machine Learning Methodology
The predictive modeling component uses `HistGradientBoostingRegressor` from Scikit-learn to estimate two primary targets:
- `total_energy_kwh_eq` – Total energy consumption.
- `co2_actual_kg` – Actual carbon emissions.
The model incorporates machine-level information, operational parameters, lag features, rolling statistics, and calendar-based features.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | HistGradientBoostingRegressor |
| Training split | 80% |
| Testing split | 20% |
| Random state | 42 |
| Data splitting | Chronological |
| Evaluation metrics | MAE, RMSE, R² |

### Model Performance

Energy prediction results on the chronological test dataset:
| Metric | Result |
|---|---:|
| RMSE | 111.5523 |
| R² | 0.9151 |

The energy prediction model achieved an R² score of approximately 91.51% on the evaluated test dataset. Carbon prediction performance is assessed separately.

## Financial Intelligence and Simulation

A key aspect of OptiCarbon is connecting industrial efficiency with financial performance.

The current configuration includes:

| Parameter | Value |
|---|---:|
| Energy cost | ₹8/kWh |
| Carbon cost | ₹2,000/tonne |
| Peak-hour premium | 20% |
| Peak-hour window | 18:00–21:00 |

One historical 90-day simulation scenario identified approximately 10,329.72 kWh in potential energy savings.

These results are scenario-based estimates against a predicted baseline and should not be interpreted as guaranteed real-world savings.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Backend / API | Flask |
| Model Persistence | Joblib |
| Data Storage | CSV, JSON |
| Version Control | Git, GitHub |
| Development Environment | VS Code |

## Project Structure

```text
OptiCarbon/
├── app.py
├── config/
│   └── module11/
├── data/
│   ├── preprocessed/
│   └── New_batch/
├── models/
│   └── module3/
├── outputs/
│   ├── module4/
│   ├── module5/
│   ├── module6/
│   ├── module7/
│   ├── module8/
│   ├── module9/
│   ├── module10/
│   └── module11/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.11 or above
- Git
- Visual Studio Code (recommended)

### Clone the Repository

```bash
git clone https://github.com/shahiltv/OptiCarbon.git
cd OptiCarbon
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the Application

```bash
python app.py
```

Ensure that the required datasets, trained model artifacts, and configuration files are available before running the application.


## Business Value

OptiCarbon explores how AI can contribute to more informed industrial decision-making by connecting operational performance with financial outcomes.

The platform aims to help organizations:

- Improve visibility into machine-level energy consumption.
- Identify significant operational inefficiencies.
- Understand the factors contributing to excessive emissions.
- Evaluate the financial implications of inefficient operations.
- Compare potential improvement strategies.
- Prioritize optimization opportunities based on estimated impact.

The broader objective is to shift from conventional energy monitoring towards explainable, financially informed industrial optimization.

## Future Enhancements

- Real-time industrial IoT and sensor integration.
- SCADA and manufacturing system integration.
- Advanced time-series forecasting.
- LLM-powered industrial analytics assistant.
- Natural-language interaction with industrial data.
- Automated optimization recommendations.
- Cloud deployment and scalable model serving.
- Continuous model monitoring and retraining.

## Limitations

- Prediction quality depends on the availability and representativeness of industrial data.
- Simulated savings require real-world validation.
- Financial estimates depend on configurable pricing assumptions.
- Operational recommendations must be validated against actual production constraints.
- Historical projections
