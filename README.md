# MediTriage – Explainable Chest X-ray Urgency Assistant

## Case Study No. 57 – Explainable Diagnosis Assistant

MediTriage is an explainable machine learning application that analyses chest X-ray images and classifies them into two review categories while providing explanations for its predictions.

The project compares an interpretable Decision Tree with a Random Forest using post-hoc explanations to study the trade-off between predictive performance and interpretability.

## Problem Statement

Hospitals may use machine learning models to identify chest X-rays that require urgent attention. However, clinicians may hesitate to trust these models when their predictions lack understandable explanations.

MediTriage addresses this problem by providing predictions along with contributing factors, model scores, uncertainty indicators and clinician review options.

## Objectives

- Classify chest X-rays into Routine Review and Urgent Review.
- Compare interpretable and ensemble machine learning models.
- Explain the factors influencing model predictions.
- Evaluate models using accuracy, precision, recall and F1-score.
- Identify potentially misleading explanations.
- Support clinician feedback and accountability.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data analysis and preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine learning |
| PyTorch | Image feature extraction |
| TorchXRayVision | Pretrained DenseNet-121 |
| Streamlit | Interactive dashboard |
| Joblib | Model storage |

## Dataset

The project uses the NIH ChestX-ray14 dataset and additional radiologist-reviewed expert annotations.

### Input Features

- Chest X-ray image
- Patient age
- Patient gender
- X-ray view position

The pretrained CheXpert DenseNet-121 extracts 11 image-derived finding scores. These scores are combined with three patient metadata features, producing a total of 14 input features.

### Classification Categories

| Class | Category |
|---|---|
| 0 | Routine Review |
| 1 | Urgent Review |

The target categories are derived from radiographic finding labels and represent urgency proxies rather than actual clinical urgency assessments.

## Data Preprocessing

- Data quality analysis
- Missing-value handling
- Duplicate-image checks
- Invalid age handling
- Patient-level data splitting
- Exploratory data analysis
- DenseNet-121 feature extraction
- Validation-based model and threshold optimization

## Machine Learning Models

### Decision Tree

Decision Tree is an inherently interpretable classifier that provides decision paths and feature-based rules explaining its predictions.

### Random Forest

Random Forest combines multiple decision trees to improve predictive performance. Feature importance and local feature perturbation are used to explain its predictions.

## Project Workflow

```mermaid
flowchart TD
    A[Chest X-ray and Patient Metadata] --> B[Data Preprocessing]
    B --> C[DenseNet-121 Feature Extraction]
    C --> D[14 Input Features]
    D --> E[Decision Tree]
    D --> F[Random Forest]
    E --> G[Urgency Proxy Prediction]
    F --> G
    G --> H[Prediction Explanation]
    H --> I[Clinician Review]
```

## Model Evaluation

The final models were trained using 20,000 NIH training images and evaluated against a validation set of 5,000 images.

Additional evaluation was performed on 810 previously evaluated chest X-rays with radiologist-reviewed expert annotations.

### Expert-Label Evaluation

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 77.16% | 81.65% | 77.22% | 79.38% |
| Random Forest | 77.90% | 81.90% | 78.52% | 80.18% |

### Original NIH Validation Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 70.10% | 57.36% | 59.60% | 58.46% |
| Random Forest | 71.22% | 59.21% | 59.38% | 59.29% |

Precision, recall and F1-score are calculated using Urgent Review as the positive class.

Random Forest achieved the strongest overall performance on the expert-labelled subset, while Decision Tree provides more direct classifier-level interpretability.

## Explainability Features

- Decision Tree decision paths
- Random Forest global feature importance
- Local feature contribution analysis
- Explanation stability analysis
- Model score and uncertainty indicators
- Model disagreement detection
- Input image quality warnings
- Clinician feedback and review
- Downloadable audit log

## Project Structure

```text
ChestPainModel/
├── .streamlit/
│   └── config.toml
├── Documentation/
│   └── ML_Report.pdf
├── models/
│   ├── binary_test_manifest.csv
│   ├── urgency_model_densenet.pkl
│   └── urgency_model_eda_candidate.pkl
├── ui/
│   ├── __init__.py
│   ├── components.py
│   ├── heatmap.py
│   └── styles.py
├── .gitignore
├── app.py
├── xray_features.py
├── NIH_model_densenet.ipynb
├── NIH_model_eda.ipynb
├── NIH_model_final.ipynb
├── README.md
└── requirements_ui.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/nishhhi11/ChestPainModel.git
cd ChestPainModel
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements_ui.txt
```

For running the training and evaluation notebooks, install the additional dependencies:

```bash
pip install pandas matplotlib seaborn ipykernel
```

## Run the Application

```bash
streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

The dashboard uses the saved EDA model checkpoint, so model retraining is not required to run the application.

The pretrained DenseNet weights may need to be downloaded during the first run.

## Training and Evaluation

The main consolidated notebook is:

```text
NIH_model_final.ipynb
```

The notebook supports two execution modes:

- `FULL_TRAINING = False`: Evaluates the existing saved EDA models.
- `FULL_TRAINING = True`: Trains a separate candidate using the available NIH training pool.

The original dataset is excluded from the GitHub repository because of its size and must be available locally to execute the notebooks.

## Limitations

- The classification targets are finding-based urgency proxies, not clinically assigned urgency levels.
- Original NIH labels may contain inaccuracies.
- Expert evaluation is limited to a previously evaluated subset of 810 PA chest X-rays.
- DenseNet features are model-derived scores rather than confirmed clinical findings.
- Model probabilities are not calibrated clinical probabilities.
- Performance on the expert subset does not establish generalization to all hospital patients.

## Conclusion

MediTriage demonstrates how explainable machine learning can combine chest X-ray classification with understandable model explanations.

The project illustrates the trade-off between interpretability and predictive performance through Decision Tree and Random Forest classifiers.

It emphasizes transparency, uncertainty awareness and human accountability in machine learning-assisted healthcare decisions.

## References

- [NIH Chest X-ray Dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC)
- [NIH Chest X-ray Expert Labels](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest)
- [TorchXRayVision](https://github.com/mlmed/torchxrayvision)
- [Scikit-learn](https://scikit-learn.org/)
- [Streamlit](https://streamlit.io/)

## Disclaimer

This project is developed for academic and educational purposes only. It is not a clinically validated medical device and must not be used as a substitute for professional medical diagnosis or clinical decision-making.