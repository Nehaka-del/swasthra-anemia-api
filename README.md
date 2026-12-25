
# SWASTHRA — Anemia Screening API

A Python-based deep learning inference API for preliminary anemia risk screening using smartphone-captured eye images.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![MobileNetV2](https://img.shields.io/badge/Model-MobileNetV2-blue?style=for-the-badge)

## Overview

This repository contains the machine learning inference component of SWASTHRA, a student research prototype exploring non-invasive preliminary anemia screening.

The project uses transfer learning with MobileNetV2 to analyze eye images and generate binary classification predictions.

## Dataset

The model was developed using the EYES-DEFY-ANEMIA dataset.

| Dataset Information | Count |
|---|---:|
| Total usable patients | 217 |
| Non-anemic patients | 126 |
| Anemic patients | 91 |
| Training patients | 151 |
| Validation patients | 33 |
| Testing patients | 33 |

Patient-level splitting was used to reduce data leakage between training, validation and testing sets.

## Model Architecture

```mermaid
flowchart TD
    A[Input Eye Image] --> B[Resize to 224 x 224]
    B --> C[Image Preprocessing]
    C --> D[MobileNetV2]
    D --> E[Global Average Pooling]
    E --> F[Dropout]
    F --> G[Dense Layer]
    G --> H[Sigmoid Output]
    H --> I[Threshold-Based Classification]
```

## Model Evaluation

The following results were obtained during the project's threshold-tuned experimental evaluation.

| Performance Metric | Result |
|---|---:|
| Accuracy | 75.76% |
| Precision | 66.67% |
| Recall | 85.71% |
| F1 Score | 75.00% |
| ROC-AUC | 0.9211 |

Selected classification threshold: 0.2711

These results are based on a small held-out test set of 33 patients and do not establish clinical validity. The metrics describe the experimental evaluation, not necessarily the currently deployed model artifact.

## Repository Structure

```text
swasthra-anemia-api/
├── .python-version
├── main.py
├── requirements.txt
├── swasthra_anemia_model_current.keras
└── README.md
```

## Installation

Clone this repository:

```bash
git clone https://github.com/Nehaka-del/swasthra-anemia-api.git
cd swasthra-anemia-api
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Refer to `main.py` and the configured deployment environment for API initialization and endpoint details.

## Related Project

[SWASTHRA Health — Frontend Application](https://github.com/Nehaka-del/swasthra-health)

## Future Improvements

- Larger and more diverse datasets
- External model validation
- Enhanced image quality assessment
- Automated API testing
- Improved inference performance
- Model monitoring and versioning

## Disclaimer

This project is an academic research prototype, not a clinically validated medical diagnostic system.

Predictions must not be used as a substitute for laboratory testing, professional medical advice or clinical diagnosis.

## Contributor

[Neha K A](https://github.com/Nehaka-del)
