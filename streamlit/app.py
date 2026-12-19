"""compare home price estimates in Streamlit"""

# course: COMP6140001 / Data Mining (BINUS University)

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# load the shared training module from the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ames_price_prediction as ames

# page settings
st.set_page_config(page_title="Ames Housing Real Estate Predictor", page_icon="🏡", layout="wide")


# keep the fitted models when a slider changes
@st.cache_resource
def load_models(revision):
    return ames.load_bundle()


# both tabs use the same saved run as the React dashboard
try:
    bundle = load_models(ames.CACHE.stat().st_mtime_ns)
except (FileNotFoundError, RuntimeError):
    st.error("Run python ames_price_prediction.py before opening this app")
    st.stop()

summary = bundle["summary"]
scores = pd.DataFrame(summary["scores"])
best = scores.Model.iloc[0]
test = summary["test"]
st.title("🏡 Ames Housing Real Estate Price Predictor")
st.caption("COMP6140001 · BINUS University · Ames sales from 2006 to 2010 · No inflation adjustment")
tab1, tab2 = st.tabs(["Interactive Valuation Predictor", "Model Analytics & Evaluation Dashboard"])

# first tab: estimate one home's price
with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Property characteristics")
        house = {
            "OverallQual": st.slider("Overall quality", 1, 10, 7),
            "GrLivArea": st.number_input("Above grade living area (sq ft)", 500, 5000, 1700, 50),
            "TotalBsmtSF": st.number_input("Basement area (sq ft)", 0, 3000, 950, 50),
            "YearBuilt": st.slider("Year built", 1900, 2010, 2003),
            "GarageArea": st.slider("Garage area (sq ft)", 0, 1400, 500, 25),
            "FullBath": st.selectbox("Full bathrooms", [1, 2, 3, 4], index=1),
            "Neighborhood": st.selectbox("Neighborhood", summary["areas"]),
        }

    with right:
        # price the same home with all five models
        predictions = ames.predict(bundle, house)
        st.metric(f"Historical sale price ({best})", f"${predictions[best]:,.2f}")
        st.caption(f"Lowest validation RMSE · Average absolute test error ${test['MAE ($)']:,.0f}")
        st.dataframe([{"Model": name, "Estimate": f"${predictions[name]:,.2f}"}
                      for name in scores.Model], hide_index=True)

# second tab: compare model performance
with tab2:
    st.subheader("Average scores across five validation folds")
    st.dataframe(scores.round(4), hide_index=True)
    st.image(str(ames.PLOTS / "model_performance_comparison.png"))
    st.subheader(f"Test results for {best} on {len(summary['errors'])} sales")
    st.dataframe(pd.DataFrame([test]).round(4), hide_index=True)
    left, right = st.columns(2)
    left.image(str(ames.PLOTS / "feature_importance.png"))
    # points above zero mean the estimate was too low
    right.image(str(ames.PLOTS / "residual_plot.png"))
