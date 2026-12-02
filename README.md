# Personality Type Predictor

The project predicts personality types based on inputs like age, gender, hand and a Likert style answer to IPIP Big Five personality type questions.

## Project structure

PersonalityPrediction App/
├── README.md
├── requirements.txt
├── eda.ipynb
├── modeling.ipynb
├── app.py
├── data/
│   ├── data.csv
│   ├── data_processed.csv
│   └── codebook.txt
├── mlflow.db
└── mlruns/            

## Setup

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## How to reproduce

1.Run eda.ipynb (produces data/data_processed.csv)
2.Run modeling.ipynb (trains and tunes several models, logging every run to MLflow)
3.Open the MLflow UI, compare the runs, and decide which one is the champion
4.Copy that run's Run ID, and paste it into the RUN_ID variable at the top of app.py
5.streamlit run app.py