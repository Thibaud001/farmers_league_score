import pandas as pd
import glob

def get_essential_columns():
    return [
        'Div', 'Date', 'Time', 'HomeTeam', 'AwayTeam',
        'FTHG', 'FTAG', 'FTR',  # FT results
        'HTHG', 'HTAG', 'HTR',  # half time results
        'HS', 'AS',             # shots
        'HST', 'AST',           # shots on target
        'HC', 'AC',             # Corners
        'HF', 'AF',             # fools
        'HY', 'AY',             # yellow cards
        'HR', 'AR'              # red cards
    ]

def filter_essential_columns(df):
    essential_cols = get_essential_columns()
    available_cols = [col for col in essential_cols if col in df.columns]
    return df[available_cols]

def load_all_seasons(data_dir="data/"):
    files = glob.glob(f"{data_dir}/F1*.csv")
    dfs = []
    for file in files:
        df = pd.read_csv(file, encoding="latin1")
        df_filtered = filter_essential_columns(df)
        dfs.append(df_filtered)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=get_essential_columns())

def filter_matches(df, home_team, away_team, n_last_matches=5):
    home_matches = df[(df["HomeTeam"] == home_team) | (df["AwayTeam"] == home_team)].tail(n_last_matches)
    away_matches = df[(df["HomeTeam"] == away_team) | (df["AwayTeam"] == away_team)].tail(n_last_matches)
    return home_matches, away_matches

def get_team_stats(df, team, n_last_matches=5):
    team_matches = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].tail(n_last_matches)

    if team_matches.empty:
        return {
            "avg_goals_scored": 0.0,
            "avg_goals_conceded": 0.0,
            "avg_shots": 0.0,
            "avg_shots_on_target": 0.0,
            "avg_corners": 0.0,
            "avg_fouls": 0.0,
            "avg_yellow_cards": 0.0,
            "avg_red_cards": 0.0
        }

    stats = {
        "avg_goals_scored": 0.0,
        "avg_goals_conceded": 0.0,
        "avg_shots": 0.0,
        "avg_shots_on_target": 0.0,
        "avg_corners": 0.0,
        "avg_fouls": 0.0,
        "avg_yellow_cards": 0.0,
        "avg_red_cards": 0.0
    }

    if "FTHG" in df.columns and "FTAG" in df.columns:
        stats["avg_goals_scored"] = team_matches.apply(
            lambda row: row["FTHG"] if row["HomeTeam"] == team else row["FTAG"], axis=1
        ).mean()
        stats["avg_goals_conceded"] = team_matches.apply(
            lambda row: row["FTAG"] if row["HomeTeam"] == team else row["FTHG"], axis=1
        ).mean()

    if "HS" in df.columns and "AS" in df.columns:
        stats["avg_shots"] = team_matches.apply(
            lambda row: row["HS"] if row["HomeTeam"] == team else row["AS"], axis=1
        ).mean()

    if "HST" in df.columns and "AST" in df.columns:
        stats["avg_shots_on_target"] = team_matches.apply(
            lambda row: row["HST"] if row["HomeTeam"] == team else row["AST"], axis=1
        ).mean()

    if "HC" in df.columns and "AC" in df.columns:
        stats["avg_corners"] = team_matches.apply(
            lambda row: row["HC"] if row["HomeTeam"] == team else row["AC"], axis=1
        ).mean()

    if "HF" in df.columns and "AF" in df.columns:
        stats["avg_fouls"] = team_matches.apply(
            lambda row: row["HF"] if row["HomeTeam"] == team else row["AF"], axis=1
        ).mean()

    if "HY" in df.columns and "AY" in df.columns:
        stats["avg_yellow_cards"] = team_matches.apply(
            lambda row: row["HY"] if row["HomeTeam"] == team else row["AY"], axis=1
        ).mean()

    if "HR" in df.columns and "AR" in df.columns:
        stats["avg_red_cards"] = team_matches.apply(
            lambda row: row["HR"] if row["HomeTeam"] == team else row["AR"], axis=1
        ).mean()

    return stats
