"""serve the React dashboard with the same models as Streamlit"""

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split

import ames_price_prediction as ames


class House(BaseModel):
    OverallQual: int = Field(ge=1, le=10)
    GrLivArea: int = Field(ge=500, le=5000)
    TotalBsmtSF: int = Field(ge=0, le=3000)
    YearBuilt: int = Field(ge=1900, le=2010)
    GarageArea: int = Field(ge=0, le=1400)
    FullBath: int = Field(ge=1, le=4)
    Neighborhood: str


folder = Path(__file__).resolve().parent
app = FastAPI()
# stop if the real sales file is missing
sales = pd.read_csv(folder.parent / "AmesHousing.csv")
X, y = ames.preprocess_data(sales)
train, test, prices, actual = train_test_split(X, y, test_size=0.2, random_state=ames.SEED)
inputs, holdout, names, encoder = ames.fit_transform_features(train, test)
scores, models = ames.train_and_evaluate_models(inputs, holdout, prices, actual, names)
best = scores.iloc[0]["Model"]
predicted = np.expm1(models[best].predict(holdout))
weights = models["Gradient Boosting Regressor"].feature_importances_
areas = sorted(X.Neighborhood.unique())
# fill in the fields that aren't on the form
defaults = {c: X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0]
            for c in X if c not in House.model_fields}
summary = {
    "areas": areas, "sales": len(sales), "scores": scores.to_dict("records"),
    "importance": [{"name": names[i], "weight": float(weights[i])}
                   for i in weights.argsort()[::-1][:15]],
    "errors": [{"price": round(p), "error": round(a - p)} for p, a in zip(predicted, actual)],
    "distribution": [{"price": int(bucket), "count": int(count)}
                     for bucket, count in (y // 10000 * 10000).value_counts().sort_index().items()],
}


@app.get("/api/summary")
def analytics():
    return summary


@app.post("/api/estimate")
def estimate(house: House):
    if house.Neighborhood not in areas:
        raise HTTPException(422, "Unknown neighborhood")
    row = pd.DataFrame([{**defaults, **house.model_dump()}], columns=X.columns)
    sample = encoder.transform(row)
    return {name: round(float(np.expm1(model.predict(sample)[0])), 2)
            for name, model in models.items()}


if (folder / "dist").is_dir():
    app.mount("/", StaticFiles(directory=folder / "dist", html=True))
