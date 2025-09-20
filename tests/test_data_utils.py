import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pytest
import pandas as pd
from app.data_utils import load_all_seasons, filter_matches, get_team_stats, get_essential_columns

@pytest.fixture
def sample_data(tmp_path):
    data = {
        "Div": ["L1", "L1"],
        "Date": ["20/09/2025", "21/09/2025"],
        "Time": ["17:00", "20:00"],
        "HomeTeam": ["PSG", "OM"],
        "AwayTeam": ["OM", "PSG"],
        "FTHG": [2, 1],
        "FTAG": [1, 2],
        "FTR": ["H", "A"],
        "HTHG": [1, 0],
        "HTAG": [0, 1],
        "HTR": ["H", "A"],
        "HS": [10, 8],
        "AS": [5, 12],
        "HST": [4, 3],
        "AST": [2, 6],
        "HC": [5, 3],
        "AC": [2, 7],
        "HF": [12, 9],
        "AF": [8, 14],
        "HY": [1, 2],
        "AY": [3, 0],
        "HR": [0, 1],
        "AR": [1, 0]
    }
    df = pd.DataFrame(data)
    file_path = tmp_path / "F1.csv"
    df.to_csv(file_path, index=False)
    return str(tmp_path)

def test_get_essential_columns():
    columns = get_essential_columns()
    assert len(columns) == 23

def test_load_all_seasons(sample_data):
    df = load_all_seasons(sample_data)
    assert len(df) == 2
    assert set(df.columns).issubset(set(get_essential_columns()))

def test_get_team_stats(sample_data):
    df = load_all_seasons(sample_data)
    stats = get_team_stats(df, "PSG")
    assert stats["avg_goals_scored"] == 2.0
    assert stats["avg_goals_conceded"] == 1.0
    assert stats["avg_shots"] == 11
    assert stats["avg_shots_on_target"] == 5
    assert stats["avg_corners"] == 6
    assert stats["avg_fouls"] == 13
    assert stats["avg_yellow_cards"] == 0.5
    assert stats["avg_red_cards"] == 0

def test_get_team_stats_empty():
    df = pd.DataFrame(columns=get_essential_columns())
    stats = get_team_stats(df, "PSG")
    assert stats == {
        "avg_goals_scored": 0.0,
        "avg_goals_conceded": 0.0,
        "avg_shots": 0.0,
        "avg_shots_on_target": 0.0,
        "avg_corners": 0.0,
        "avg_fouls": 0.0,
        "avg_yellow_cards": 0.0,
        "avg_red_cards": 0.0
    }

def test_filter_matches(sample_data):
    df = load_all_seasons(sample_data)
    home_matches, away_matches = filter_matches(df, "PSG", "OM")
    assert len(home_matches) == 2
    assert len(away_matches) == 2
