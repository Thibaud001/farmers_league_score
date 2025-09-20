import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import os
from app.data_utils import load_all_seasons, get_team_stats
from app.model import ScorePredictor

st.set_page_config(page_title="Ligue 1 Score Predictor", layout="wide")

# Charger les données
@st.cache_data
def load_data():
    return load_all_seasons()

df = load_data()

model = ScorePredictor()
model_path = 'app/model.pkl'

if os.path.exists(model_path):
    model.load_model(model_path)
else:
    with st.spinner("Training the model..."):
        model.train(df, model_path)

st.title("Score predictor - Ligue 1")
teams = sorted(df["HomeTeam"].unique())
home_team = st.selectbox("Home team", teams, index=teams.index("PSG") if "PSG" in teams else 0)
away_team = st.selectbox("Away team", teams, index=teams.index("OM") if "OM" in teams else 1)

if st.button("Score prediction"):
    try:
        home_stats = get_team_stats(df, home_team)
        away_stats = get_team_stats(df, away_team)
        predicted_home, predicted_away = model.predict(home_stats, away_stats)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(f"{home_team}", predicted_home)
        with col2:
            st.write("**vs**")
        with col3:
            st.metric(f"{away_team}", predicted_away)

        st.subheader("Most recent stats")
        stats_df = pd.DataFrame({
            f"{home_team}": pd.Series(home_stats).rename(lambda x: x.replace("avg_", "").replace("_", " ").title()),
            f"{away_team}": pd.Series(away_stats).rename(lambda x: x.replace("avg_", "").replace("_", " ").title())
        })
        st.dataframe(stats_df, use_container_width=True)
    except Exception as e:
        st.error(f"Erreur: {e}")

