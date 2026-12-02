from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import streamlit as st
from mlflow.tracking import MlflowClient

st.set_page_config(page_title="Personality type predictor")

tracking_db = Path(__file__).resolve().with_name("mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
RUN_ID = "5a3c3cecba164c1aa280610e0b89072a"


@st.cache_resource
def load_model(run_id: str):
    if not run_id:
        raise RuntimeError("Set RUN_ID to the run ID printed by the notebook.")

    client = MlflowClient()
    run = client.get_run(run_id)
    logged_models = client.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        max_results=1,
    )
    if logged_models:
        return mlflow.sklearn.load_model(logged_models[0].model_uri)

    if any(artifact.path == "model" for artifact in client.list_artifacts(run_id)):
        return mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    raise RuntimeError(
        f"Run {run_id} has no logged model. Use a trained model run ID from the notebook."
    )


model = load_model(RUN_ID)

st.title("Personality type predictor")
st.write("Rate each questionnaire item from 1 to 5, then enter your demographic details.")

score_groups = {
    "N items": [f"N{i}" for i in range(1, 11)],
    "E items": ["E1", "E3", "E4", "E5", "E7", "E9", "E10"],
    "A/C items": ["A4", "C4"],
}

with st.form("personality_prediction"):
    scores = {}
    for group_name, feature_names in score_groups.items():
        st.subheader(group_name)
        columns = st.columns(2)
        for index, feature_name in enumerate(feature_names):
            with columns[index % 2]:
                scores[feature_name] = st.slider(
                    f"{feature_name} score",
                    min_value=1,
                    max_value=5,
                    value=3,
                    key=f"score_{feature_name}",
                )

    st.subheader("About you")
    age_col, gender_col, hand_col = st.columns(3)
    age = age_col.number_input("Age", min_value=13, max_value=100, value=30, step=1)
    gender = gender_col.selectbox("Gender", ["Female", "Male", "Other"])
    hand = hand_col.selectbox("Handedness", ["Both", "Left", "Right"])
    submitted = st.form_submit_button("Predict personality type", type="primary")

if submitted:
    input_values = {
        **scores,
        "age": age,
        "gender": gender,
        "hand": hand,
    }
    input_data = pd.DataFrame([input_values], columns=model.feature_names_in_)
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    st.success(f"Predicted personality type: {prediction}")
    st.metric("Top-class probability", f"{probabilities.max():.1%}")
