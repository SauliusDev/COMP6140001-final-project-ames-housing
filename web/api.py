"""serve the React dashboard with the same models as Streamlit"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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
# load the saved models once when the server starts
bundle = ames.load_bundle()
summary = bundle["summary"]


@app.get("/api/summary")
def analytics():
    return summary


@app.post("/api/estimate")
def estimate(house: House):
    if house.Neighborhood not in summary["areas"]:
        raise HTTPException(422, "Unknown neighborhood")
    return ames.predict(bundle, house.model_dump())


if (folder / "dist").is_dir():
    app.mount("/", StaticFiles(directory=folder / "dist", html=True))
