from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()
ai = joblib.load('pokemon_ai_v1.pkl')

@app.post("/predict")
def predict(data: dict):
    # This uses the same logic from your predictor script
    n_enc = ai['le_name'].transform([data["name"]])[0]
    r_enc = ai['le_rarity'].transform([data["rarity"]])[0]
    s_enc = ai['le_set'].transform([data["set_name"]])[0]
    t_enc = ai['le_type'].transform(['Pokémon'])[0]
    
    # Use your saved model to predict
    features = [[r_enc, t_enc, data["hp"], data["year"], s_enc, n_enc, 1]]
    price_log = ai['model'].predict(features)[0]
    return {"price": float(np.expm1(price_log))}