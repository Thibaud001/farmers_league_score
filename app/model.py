from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import joblib
from app.data_utils import get_team_stats

class ScorePredictor:
    def __init__(self):
        self.home_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.away_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False

    def prepare_data(self, df):
        data = []
        for idx, row in df.iterrows():

            past_matches = df[df['Date'] < row['Date']]
            if len(past_matches) == 0:
                continue

            home_team = row['HomeTeam']
            away_team = row['AwayTeam']


            home_stats = get_team_stats(past_matches, home_team)
            away_stats = get_team_stats(past_matches, away_team)


            data_row = {
                **{f'home_{k}': v for k, v in home_stats.items()},
                **{f'away_{k}': v for k, v in away_stats.items()},
                'home_goals': row['FTHG'],
                'away_goals': row['FTAG']
            }
            data.append(data_row)
        return pd.DataFrame(data)

    def train(self, df, save_path='app/model.pkl'):
        data = self.prepare_data(df)
        if not data.empty:
            X = data.drop(columns=['home_goals', 'away_goals'], errors='ignore')
            y_home = data['home_goals']
            y_away = data['away_goals']

            if not X.empty and len(y_home) == len(X) and len(y_away) == len(X):
                self.home_model.fit(X, y_home)
                self.away_model.fit(X, y_away)
                self.is_trained = True

                # Sauvegarder le modèle
                joblib.dump({
                    'home_model': self.home_model,
                    'away_model': self.away_model
                }, save_path)
                print("Model trained and saved")
            else:
                print("Not enough data to train the model.")
        else:
            print("No data available to train.")

    def load_model(self, load_path='app/model.pkl'):
        try:
            models = joblib.load(load_path)
            self.home_model = models['home_model']
            self.away_model = models['away_model']
            self.is_trained = True
            print("Model loaded.")
        except FileNotFoundError:
            print("No model found.")

    def predict(self, home_stats, away_stats):
        if not self.is_trained:
            raise Exception("No trained model. first call train().")

        X = pd.DataFrame([{
            **{f'home_{k}': v for k, v in home_stats.items()},
            **{f'away_{k}': v for k, v in away_stats.items()}
        }])

        predicted_home = max(0, int(round(self.home_model.predict(X)[0])))
        predicted_away = max(0, int(round(self.away_model.predict(X)[0])))
        return predicted_home, predicted_away

