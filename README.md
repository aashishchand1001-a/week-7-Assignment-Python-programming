# PulseCare Visual Health Report

Python report that analyzes the 60,000-record synthetic PulseCare patient monitoring dataset and generates three visualizations:

- Systolic blood pressure by predicted disease, including IQR outlier counts
- Systolic versus diastolic blood pressure, grouped by blood pressure alert
- Average heart rate by predicted disease and heart rate alert

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Place `Synthetic_patient-HealthCare-Monitoring_dataset.csv` in the project directory, then run:

```bash
python pulsecare_visual_report.py
```

The generated PNG files are saved in the `figures/` directory.
