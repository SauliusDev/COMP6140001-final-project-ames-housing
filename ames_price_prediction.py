"""
compare five models for predicting home prices in Ames
course: COMP6140001 / Data Mining (BINUS University)

how we use the KDD process (Knowledge Discovery in Databases)

step 1 data selection
use Ames housing records with SalePrice as the target

step 2 preprocessing
remove outliers from training rows only
use training data to fill missing values

step 3 transformation
scale numeric features and encode categories

step 4 data mining
train five regression models on log prices using the same five folds

step 5 interpretation and evaluation
choose the model with the lowest validation RMSE in dollars
check its test errors and plot residuals and feature importance
"""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# regression models
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

# evaluation metrics
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CSV = DATA / "AmesHousing.csv"
CACHE = ROOT / ".models" / "ames.joblib"
PLOTS = ROOT / "output_plots"
SEED = 42
FEATURES = ["OverallQual", "GrLivArea", "TotalBsmtSF", "YearBuilt", "GarageArea", "FullBath", "Neighborhood"]
MODELS = {
    "Linear Regression": LinearRegression(tol=1e-10),
    "Ridge Regression": Ridge(alpha=10, random_state=SEED),
    "Decision Tree Regressor": DecisionTreeRegressor(max_depth=8, min_samples_split=10, random_state=SEED),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1),
    "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=SEED),
}


# step 1 data selection
def load_data():
    """use the real sales file for every run"""
    sales = pd.read_csv(CSV)
    sales.columns = sales.columns.str.replace(" ", "")
    y = sales.pop("SalePrice")
    # leave record IDs out of the model
    X = sales.drop(columns=["Order", "PID"])
    for column in ["MSSubClass", "MoSold", "YrSold"]:
        X[column] = X[column].astype(str)
    return X, y


# step 2 preprocessing
def training_rows(X, y):
    # skip unusually cheap sales of large homes only while fitting
    keep = ~((X.GrLivArea > 4000) & (y < 300000))
    return X.loc[keep], y.loc[keep]


def fill_frontage(train, other):
    """only the full benchmark uses street frontage"""
    medians = train.groupby("Neighborhood").LotFrontage.median()
    fallback = train.LotFrontage.median()

    def fill(rows):
        values = rows.LotFrontage.fillna(rows.Neighborhood.map(medians)).fillna(fallback)
        return rows.assign(LotFrontage=values)

    return fill(train), fill(other)


# step 3 transformation
def pipeline(X, model):
    numbers = X.select_dtypes(include="number").columns.tolist()
    categories = X.columns.difference(numbers).tolist()
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="None"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    inputs = ColumnTransformer([("num", numeric, numbers), ("cat", categorical, categories)])
    # train on log prices and convert predictions back to dollars
    return make_pipeline(inputs, TransformedTargetRegressor(
        regressor=clone(model), func=np.log1p, inverse_func=np.expm1
    ))


def metrics(actual, predicted):
    return {
        "RMSE ($)": root_mean_squared_error(actual, predicted),
        "MAE ($)": mean_absolute_error(actual, predicted),
        "R²": r2_score(actual, predicted),
        "MAPE (%)": mean_absolute_percentage_error(actual, predicted) * 100,
    }


# step 4 data mining
def validate(X, y):
    """compare the form with the full records on the same validation rows"""
    rows = []
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (fit, val) in enumerate(folds.split(X), 1):
        print(f"validation fold {fold}/5", flush=True)
        train, target = training_rows(X.iloc[fit], y.iloc[fit])
        full, validation = fill_frontage(train, X.iloc[val])
        # recreate the old form using defaults learned inside this fold
        assumed = validation.copy()
        for col in full.columns.difference(FEATURES):
            s = full[col]
            assumed[col] = s.median() if pd.api.types.is_numeric_dtype(s) else s.mode().iloc[0]

        for name, model in MODELS.items():
            small = pipeline(train[FEATURES], model).fit(train[FEATURES], target)
            large = pipeline(full, model).fit(full, target)
            for scenario, prediction in [
                ("seven", small.predict(X.iloc[val][FEATURES])),
                ("full", large.predict(validation)),
                ("defaults", large.predict(assumed)),
            ]:
                rows.append({"Scenario": scenario, "Model": name, "Fold": fold,
                             **metrics(y.iloc[val], prediction)})
    return pd.DataFrame(rows)


def rank(folds, scenario):
    subset = folds.loc[folds.Scenario == scenario].drop(columns=["Fold", "Scenario"])
    return subset.groupby("Model").mean().sort_values("RMSE ($)").reset_index()


def fingerprint():
    return {
        "dataset_sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ["numpy", "scipy", "pandas", "scikit-learn", "joblib"]},
        "seed": SEED,
    }


def load_bundle():
    """reuse models trained locally with the same code and data"""
    if not CACHE.exists() or json.loads(CACHE.with_suffix(".json").read_text()) != fingerprint():
        raise RuntimeError("Run python ames_price_prediction.py in this environment before starting the app")
    return joblib.load(CACHE)


def predict(bundle, house):
    row = pd.DataFrame([house])[FEATURES]
    return {name: round(float(model.predict(row)[0]), 2) for name, model in bundle["models"].items()}


# step 5 interpretation and evaluation
def plot_results(scores, errors, importance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(exist_ok=True)

    def save(name):
        plt.tight_layout()
        plt.savefig(PLOTS / f"{name}.png", dpi=180)
        plt.close()

    # compare validation errors across the five models
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, metric in zip(axes, ["RMSE ($)", "R²"]):
        ax.barh(scores.Model, scores[metric])
        ax.set_title(f"Mean validation {metric}")
    axes[0].invert_yaxis()
    save("model_performance_comparison")

    # points above zero mean the estimate was too low
    plt.scatter(errors.price, errors.error, alpha=0.5)
    plt.axhline(0, color="black", lw=1)
    plt.title(f"Test residuals: {scores.Model.iloc[0]}")
    plt.xlabel("Estimated sale price ($)")
    plt.ylabel("Actual minus estimated price ($)")
    save("residual_plot")

    # combine the neighborhood indicators into one bar
    plt.barh(importance.name, importance.weight)
    plt.gca().invert_yaxis()
    plt.title("Gradient Boosting feature importance")
    save("feature_importance")


def main():
    X, y = load_data()
    # reserve 20% before cleaning or learning any defaults
    dev, test, prices, actual = train_test_split(X, y, test_size=0.20, random_state=SEED)
    folds = validate(dev, prices)
    scores = rank(folds, "seven")
    best = scores.Model.iloc[0]
    # refit all five for the comparison view
    train, target = training_rows(dev[FEATURES], prices)
    models = {name: pipeline(train, model).fit(train, target) for name, model in MODELS.items()}
    # only the winner sees the test houses
    predicted = models[best].predict(test[FEATURES])
    final = metrics(actual, predicted)
    errors = pd.DataFrame({"price": predicted, "error": actual.to_numpy() - predicted})
    tree = models["Gradient Boosting Regressor"]
    weights = tree[-1].regressor_.feature_importances_
    numeric = tree[0].transformers_[0][2]
    importance = pd.DataFrame({"name": numeric + ["Neighborhood"],
                               "weight": [*weights[:len(numeric)], weights[len(numeric):].sum()]})
    importance = importance.sort_values("weight", ascending=False)
    summary = {
        "areas": sorted(train.Neighborhood.unique()), "sales": len(X),
        "scores": scores.to_dict("records"), "test": final,
        "importance": importance.to_dict("records"), "errors": errors.round().to_dict("records"),
        "distribution": [{"price": int(k), "count": int(v)}
                         for k, v in (y // 10000 * 10000).value_counts().sort_index().items()],
    }
    folds.to_csv(DATA / "validation_folds.csv", index=False)
    scores.to_csv(DATA / "model_evaluation_metrics.csv", index=False)
    report = {**fingerprint(), "features": FEATURES, "development": len(dev), "training": len(train),
              "test_rows": len(test), "winner": best, "test": final}
    (DATA / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_results(scores, errors, importance)
    CACHE.parent.mkdir(exist_ok=True)
    joblib.dump({"models": models, "summary": summary}, CACHE, compress=3)
    CACHE.with_suffix(".json").write_text(json.dumps(fingerprint()))
    print(folds.groupby(["Model", "Scenario"])["RMSE ($)"].mean().unstack().round(2))
    print(best, final)


if __name__ == "__main__":
    main()
