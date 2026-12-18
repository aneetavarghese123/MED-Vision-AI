# MedVision AI: Reliable Multimodal Medical Vision-Language Framework

A Django research web app for chest X-ray analysis. You upload one chest X-ray and can then run four analyses on it:

- **Image classification** (NORMAL vs PNEUMONIA) with four models: BioMedCLIP, Matched MedCLIP, ResNet50 and DenseNet121, plus a consensus across them
- **Conformal prediction**: prediction sets with 90% and 95% coverage targets, using MAPIE, TorchCP and randomized APS
- **Medical report retrieval**: the 5 most similar radiology reports, found with BioMedCLIP from a library of 2,673 IU Chest X-ray reports
- **Corruption robustness**: accuracy and coverage under Gaussian noise, blur, brightness and contrast changes, at three severity levels each

A **Model Performance** page summarises the results of the research evaluation.

## Screenshots

### Dashboard
![Dashboard](screenshots/01_dashboard.png)

### Research performance
![Research performance](screenshots/02_research_performance.png)

### Research graphs

| Expected calibration error | Conformal framework agreement |
|---|---|
| ![ECE comparison](myapp/static/research_graphs/classification/11_ece_comparison.png) | ![Framework agreement](myapp/static/research_graphs/frameworks/08_framework_agreement_heatmap.png) |
| **Clean vs corrupted accuracy** | **Model consensus** |
| ![Clean vs corrupted accuracy](myapp/static/research_graphs/classification/02_clean_vs_corrupted_accuracy.png) | ![Consensus heatmap](myapp/static/research_graphs/consensus/01_consensus_heatmap.png) |

## Key results

| Metric | Value |
|---|---|
| Best clean test accuracy (Matched MedCLIP) | 94.50% on 618 held-out test images |
| Mean accuracy under corruption (Matched MedCLIP) | 91.59% across 12 corruption conditions |
| Conformal coverage targets | 90% / 95% |
| Data splits | 3,327 train / 713 validation / 713 calibration / 618 test |

## Project structure

```
Medical_Vision_Language/
├── manage.py
├── medical_project/        # Django settings and URLs
├── myapp/                  # Web app: views, services, templates, static files
│   ├── model_comparison_service.py   # Runs the 4 classifiers
│   ├── conformal_service.py          # Conformal prediction sets
│   ├── retrieval_service.py          # BioMedCLIP report retrieval
│   ├── corruption_image_service.py   # Corrupted image generation
│   ├── performance_service.py        # Research performance data
│   ├── templates/
│   └── static/research_graphs/       # Research graphs
├── ai_training/            # Training, feature extraction and evaluation scripts
│   └── classification/     # Classifier training, conformal calibration, inference
├── requirements_main.txt     # Main environment (venv)
├── requirements_medclip.txt  # MedCLIP environment (venv_medclip)
└── test_*.py               # Service tests
```

## Setup

The app needs **two virtual environments**, because MedCLIP's dependencies conflict with the other models. Matched MedCLIP inference runs in `venv_medclip` as a subprocess, and everything else runs in `venv`.

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements_main.txt
venv\Scripts\pip install MAPIE==1.6.0 torchcp==1.2.1

python -m venv venv_medclip
venv_medclip\Scripts\pip install -r requirements_medclip.txt
```

Run the app:

```powershell
venv\Scripts\python manage.py migrate
venv\Scripts\python manage.py runserver 8001
```

Then open http://localhost:8001. (Port 8001 avoids a clash with other apps that use the default port 8000.)

Set the `DJANGO_SECRET_KEY` environment variable to your own key. Without it, the app falls back to an insecure placeholder that is only suitable for local development.

## Not included in this repository

These are too large for GitHub, so they are excluded via `.gitignore`. You need them locally to run the analyses:

- `dataset/`: the IU Chest X-ray dataset and the chest X-ray pneumonia classification dataset
- `pretrained/` and `hf_cache/`: pretrained MedCLIP and BioMedCLIP weights
- trained checkpoints and extracted features (`*.pt`, `*.pth`, `*.npz`) under `ai_training/`
- generated results under `ai_training/**/results/`

## Tech stack

Django 5.2 · PyTorch · open_clip (BioMedCLIP) · MedCLIP · torchvision (ResNet50, DenseNet121) · MAPIE · TorchCP · Chart.js

> Research prototype. It is not a medical device and must not be used for clinical diagnosis.
