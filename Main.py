import os
import joblib
import gdown
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# 1. DOWNLOAD THE BRAIN FROM GOOGLE DRIVE
# Replace the part between the ' ' with YOUR Google Drive link
file_url = 'https://drive.google.com/file/d/1o5ofWq0jWnDso7Sop9rhKahg1-tnSMTJ/view?usp=share_link'
output = 'pokemon_ai_v1.pkl'

if not os.path.exists(output):
    print("📥 Downloading brain from Google Drive...")
    gdown.download(file_url, output, quiet=False, fuzzy=True)

# 2. LOAD THE BRAIN
ai_data = joblib.load(output)

class CardRequest(BaseModel):
    name: str
    set_name: str
    rarity: str
    hp: float
    year: int

@app.post("/predict")
def predict(card: CardRequest):
    try:
        n_enc = ai_data['le_name'].transform([card.name.title()])[0]
        r_enc = ai_data['le_rarity'].transform([card.rarity.title()])[0]
        s_enc = ai_data['le_set'].transform([card.set_name.title()])[0]
        t_enc = ai_data['le_type'].transform(['Pokémon'])[0]
        
        d_score = 10 if any(p in card.name.title() for p in ['Charizard', 'Pikachu']) else 1
        features = [[r_enc, t_enc, card.hp, card.year, s_enc, n_enc, d_score]]
        
        price_log = ai_data['model'].predict(features)[0]
        return {"price": round(float(np.expm1(price_log)), 2)}
    except Exception as e:
        return {"error": str(e)}
