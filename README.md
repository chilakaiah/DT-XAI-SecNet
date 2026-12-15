[![DOI](https://zenodo.org/badge/github/1497614882.svg)](https://doi.org/10.5281/zenodo.25234124)

# DT-XAI-SecNet
## Digital Twin and Explainable AI-Based Cybersecurity Framework for Cyber-Physical Systems

## Overview

DT-XAI-SecNet is an advanced cybersecurity framework designed to detect, classify, and analyze cyberattacks in Cyber-Physical Systems (CPS).

The framework integrates machine learning, deep learning, adaptive prediction fusion, Digital Twin technology, and Explainable Artificial Intelligence (XAI) to improve cyberattack detection and threat assessment.

It combines Random Forest, XGBoost, CNN-BiLSTM, and Temporal Convolutional Networks (TCN) to identify different types of cyber threats. An adaptive fusion mechanism combines model predictions based on reliability and confidence.

The Digital Twin component verifies uncertain alerts by comparing observed system behaviour with expected system behaviour. Explainability techniques such as SHAP, LIME, and Temporal Attention provide insights into model predictions and help security analysts understand detected threats.

## Key Features

- Multi-model cyberattack detection and classification.
- Machine Learning and Deep Learning integration.
- Adaptive prediction fusion based on model reliability and confidence.
- Digital Twin-based threat verification.
- Explainable AI using SHAP and LIME.
- Temporal Attention for identifying important time steps.
- Binary and multiclass attack classification.
- Cross-dataset evaluation and transfer learning.
- Model performance evaluation and visualization.
- Automated threat assessment and reporting.
- CPU and GPU execution support.

## Objectives

1. Develop an intelligent framework for detecting cyberattacks in Cyber-Physical Systems.
2. Integrate multiple machine learning and deep learning models for accurate attack classification.
3. Implement adaptive fusion to combine predictions from different models.
4. Use Digital Twin technology to verify suspicious system behaviour.
5. Apply Explainable AI techniques to improve model transparency.
6. Evaluate the framework using multiple cybersecurity benchmark datasets.
7. Generate detailed performance reports, threat assessments, and visualizations.

## Technologies Used

### Programming Language
- Python

### Machine Learning
- Random Forest
- XGBoost
- Logistic Regression
- Support Vector Machine (SVM)

### Deep Learning
- Convolutional Neural Network (CNN)
- Bidirectional Long Short-Term Memory (BiLSTM)
- Temporal Convolutional Network (TCN)
- Neural Network Encoder

### Explainable Artificial Intelligence
- SHAP
- LIME
- Temporal Attention

### Digital Twin
- Behavioural modelling
- Anomaly verification
- Temporal state analysis
- Sensor and actuator relationship analysis

### Libraries and Frameworks
- NumPy
- Pandas
- SciPy
- Scikit-learn
- PyTorch
- XGBoost
- SHAP
- LIME
- Optuna
- Matplotlib
- PyYAML
- Joblib
- OpenPyXL
- Pytest

## Datasets

The framework supports four cybersecurity benchmark datasets.

| Dataset | Description |
|---|---|
| SWaT 2015 | Secure Water Treatment testbed dataset |
| WADI A1 | Water Distribution testbed dataset |
| HAI 20.07 | HIL-based Augmented ICS dataset |
| Edge-IIoTset | IoT and Industrial IoT cybersecurity dataset |


## Proposed Methodology

### 1. Data Collection and Preprocessing

- Collect cybersecurity data from benchmark datasets.
- Process timestamped records and numerical features.
- Handle missing values and duplicate records.
- Extract temporal features.
- Perform chronological training, validation, and testing splits.

### 2. Machine Learning Models

Random Forest and XGBoost are used to identify attack patterns and classify malicious activities using extracted feature representations.

### 3. Deep Learning Models

CNN-BiLSTM and Temporal Convolutional Networks are used to learn spatial and temporal patterns from data.

### 4. Adaptive Prediction Fusion

The framework combines predictions from multiple models using reliability and confidence measurements.

This mechanism helps produce a final classification by considering the performance and confidence of individual models.

### 5. Digital Twin-Based Verification

The Digital Twin component models expected system behaviour and compares it with observed behaviour.

It evaluates:
- Sensor behaviour.
- Actuator behaviour.
- State transitions.
- System constraints.
- Behavioural deviations.

Uncertain alerts are further evaluated using the Digital Twin verification mechanism.

### 6. Explainable AI

The framework incorporates:

- SHAP: Identifies important feature contributions.
- LIME: Explains individual model predictions.
- Temporal Attention: Highlights important time steps in data.

### 7. Performance Evaluation

The framework evaluates model performance using classification metrics, computational measurements, and threat detection analysis.

## Model Evaluation Metrics

The following evaluation metrics are supported:

- Accuracy
- Precision
- Recall
- F1-Score
- Macro F1-Score
- ROC-AUC
- Confusion Matrix
- False Positive Rate
- False Negative Rate
- Detection Latency
- Computational Time

## Project Structure

```text
DT-XAI-SecNet/
│
├── main.py
├── run_demo.py
├── run_experiments.py
├── predict.py
├── transfer.py
│
├── secnet/
│   ├── __init__.py
│   ├── data.py
│   ├── experiments.py
│   ├── explain.py
│   ├── fusion.py
│   ├── metrics.py
│   ├── models.py
│   ├── pipeline.py
│   ├── plots.py
│   └── twin.py
│
├── configs/
│   └── settings.yaml
│
├── notebooks/
│   └── DT-XAI-SecNet.ipynb
│
├── tests/
│   └── test_secnet.py
│
├── requirements.txt
├── requirements-paper.txt
├── pyproject.toml
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.11 or Python 3.12
- pip
- Git
- VS Code or Jupyter Notebook
- CUDA-compatible GPU (optional)

### Step 1: Clone the Repository

### Step 2: Create a Virtual Environment

**Windows:**

```bash
py -3.12 -m venv .venv
```

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

### Step 4: Run the Project

Run the demonstration:

```bash
python run_demo.py
```

Run binary attack detection:

```bash
python main.py --dataset swat --data data/raw --task binary
```

Run multiclass attack classification:

```bash
python main.py --dataset hai --data data/raw --task multi
```

Run experiments:

```bash
python run_experiments.py --quick --explain 4 --repeats 2
```

Run cross-dataset transfer evaluation:

```bash
python transfer.py --source swat --target wadi --data data/raw
```

### Step 5: Run Tests

```bash
python -m pytest -q
```

## Execution Options

| Option | Description |
|---|---|
| `--dataset` | Select SWaT, WADI, HAI, Edge-IIoTset, or all |
| `--task` | Select binary, multi, or shared classification |
| `--data` | Specify the dataset directory |
| `--out` | Specify the output directory |
| `--device` | Select CPU or CUDA |
| `--seed` | Set the random seed |
| `--all-seeds` | Run with multiple seeds |
| `--explain` | Generate local explanations |
| `--tune` | Enable parameter optimization |
| `--latency` | Enable latency evaluation |

For additional options:

```bash
python main.py --help
```

## Output and Results

The framework generates structured evaluation results and visualization files.

### Performance Reports

- Model performance metrics.
- Classification reports.
- Per-class evaluation.
- Prediction results.
- Training and validation loss.
- Threat assessment reports.
- Event detection results.
- Cross-dataset evaluation reports.

### Explainability Results

- SHAP feature contribution analysis.
- LIME explanations.
- Temporal attention visualizations.
- Model contribution analysis.
- Digital Twin deviation evidence.

### Output Directory

```text
results/
└── benchmark/
    └── swat/
        └── binary/
            └── 42/
                

## Configuration

The main configuration file is:

```text
configs/settings.yaml
```

It contains model parameters, random seeds, dataset settings, and experiment configurations.

Dataset-specific configuration can be provided through `schema.yaml` files inside the corresponding dataset directories.

## GPU Support

The framework supports CPU and CUDA execution through PyTorch.

To execute using CPU:

```bash
python main.py --dataset swat --data data/raw --task binary --device cpu
```

To execute using CUDA:

```bash
python main.py --dataset swat --data data/raw --task binary --device cuda
```

## Documentation

Additional project documentation:

- `docs/data.md` – Dataset preparation and configuration.
- `docs/methods.md` – Methodology and implementation details.
- `docs/tested.txt` – Tested package versions.
- `notebooks/DT-XAI-SecNet.ipynb` – Jupyter Notebook implementation.

## Applications

- Industrial Control System (ICS) Security.
- Smart Manufacturing.
- Industrial IoT Security.
- Critical Infrastructure Protection.
- Water Treatment and Distribution Systems.
- Cyber-Physical System Monitoring.
- Network Intrusion Detection.
- Intelligent Threat Analysis.

## Future Enhancements

- Real-time cybersecurity monitoring.
- Integration with live industrial data streams.
- Advanced Digital Twin synchronization.
- Improved cross-domain attack detection.
- Advanced explainability techniques.
- Integration with security monitoring dashboards.
- Scalable deployment for industrial environments.

## Citation
**DT-XAI-SecNet – Intelligent Cybersecurity Through Digital Twins and Explainable AI.**
