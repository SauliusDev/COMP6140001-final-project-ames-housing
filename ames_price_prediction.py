"""compare five models for predicting home prices in Ames"""

# course: COMP6140001 / Data Mining (BINUS University)

import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# regression models
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# evaluation metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

# keep the same split across runs
SEED = 42
np.random.seed(SEED)


# step 1: load the sales data
def load_data(file_path="AmesHousing.csv"):
    """check for a local file before downloading the dataset"""
    if os.path.exists(file_path):
        print(f"[STEP 1] Loading dataset from local file: '{file_path}'...")
        df = pd.read_csv(file_path)
    elif os.path.exists("train.csv"):
        print("[STEP 1] Loading dataset from local 'train.csv'...")
        df = pd.read_csv("train.csv")
    else:
        print("[STEP 1] Downloading Ames Housing Dataset from public mirror...")
        url = "https://raw.githubusercontent.com/SelvaPrabhakaran/datasets/master/AmesHousing.csv"
        try:
            urllib.request.urlretrieve(url, "AmesHousing.csv")
            df = pd.read_csv("AmesHousing.csv")
            print("Successfully downloaded 'AmesHousing.csv'.")
        except Exception as e:
            print(f"Download failed ({e}). Generating synthetic Ames data...")
            # use sample data if the download fails
            df = generate_synthetic_ames_data()
            
    print(f"Loaded dataset: {df.shape[0]} records, {df.shape[1]} columns.")
    return df

def generate_synthetic_ames_data(n_samples=1000):
    """make sample sales for offline testing"""
    neighborhoods = ['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 'NridgHt', 'StoneBr']
    data = {
        'Order': np.arange(1, n_samples + 1),
        'MSSubClass': np.random.choice([20, 30, 60, 70, 120], size=n_samples),
        'Overall Qual': np.random.randint(1, 11, size=n_samples),
        'Gr Liv Area': np.random.normal(1500, 500, n_samples).clip(600, 4500),
        'Total Bsmt SF': np.random.normal(1000, 400, n_samples).clip(0, 3000),
        'Lot Frontage': np.random.normal(70, 20, n_samples).clip(20, 150),
        'Year Built': np.random.randint(1920, 2010, size=n_samples),
        'Full Bath': np.random.randint(1, 4, size=n_samples),
        'Garage Area': np.random.normal(450, 150, n_samples).clip(0, 1200),
        'Neighborhood': np.random.choice(neighborhoods, size=n_samples),
        'Kitchen Qual': np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], size=n_samples),
        'Exter Qual': np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], size=n_samples)
    }
    base_price = (data['Gr Liv Area'] * 85 + 
                  data['Overall Qual'] * 16000 + 
                  data['Total Bsmt SF'] * 45 + 
                  (data['Year Built'] - 1900) * 550 + 
                  data['Garage Area'] * 55 + 
                  np.random.normal(0, 18000, n_samples))
    data['SalePrice'] = np.clip(base_price, 35000, 750000)
    return pd.DataFrame(data)


# step 2: clean the sales records
def preprocess_data(df):
    """separate the sale price from the property details"""
    df = df.copy()
    df.columns = [c.replace(' ', '') for c in df.columns]
    
    target_col = 'SalePrice'
    if target_col not in df.columns:
        raise ValueError("Target variable 'SalePrice' missing from dataset.")

    # leave record IDs out of the model
    cols_to_drop = [c for c in ['Order', 'PID', 'Id'] if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # skip unusually cheap sales of very large homes
    if 'GrLivArea' in df.columns:
        outlier_mask = (df['GrLivArea'] > 4000) & (df[target_col] < 300000)
        num_outliers = outlier_mask.sum()
        if num_outliers > 0:
            print(f"[STEP 2] Removing {num_outliers} severe outlier(s) (GrLivArea > 4000 sq ft & SalePrice < $300k)...")
            df = df[~outlier_mask].reset_index(drop=True)

    # treat building codes and sale dates as categories
    for cat_num_col in ['MSSubClass', 'MoSold', 'YrSold']:
        if cat_num_col in df.columns:
            df[cat_num_col] = df[cat_num_col].astype(str)

    # fill missing frontage with the neighborhood median
    if 'LotFrontage' in df.columns and 'Neighborhood' in df.columns:
        df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
            lambda x: x.fillna(x.median())
        )

    X = df.drop(columns=[target_col])
    y = df[target_col]

    print(f"[STEP 2] Preprocessing completed. Feature space: {X.shape[1]} variables.")
    return X, y


# step 3: prepare the model inputs
def fit_transform_features(X_train, X_test):
    """scale numeric values and encode categories"""
    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    num_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

    # reuse the training set rules on the test rows
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # match each label to its encoded column
    encoded_cat_names = preprocessor.named_transformers_['cat']['encoder'].get_feature_names_out(cat_cols)
    all_feature_names = num_cols + list(encoded_cat_names)

    return X_train_trans, X_test_trans, all_feature_names, preprocessor


# step 4: train and compare the five models
def train_and_evaluate_models(X_train_trans, X_test_trans, y_train, y_test, feature_names):
    """rank models by test RMSE in dollars"""
    # log prices reduce the influence of expensive homes
    y_train_log = np.log1p(y_train)
    y_test_actual = y_test.values

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0, random_state=SEED),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=8, min_samples_split=10, random_state=SEED),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=SEED)
    }

    results = []
    fitted_models = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n" + "="*75)
    print(" [STEP 4] TRAINING & EVALUATING 5 REGRESSION MODELS ")
    print("="*75)

    for name, model in models.items():
        # check each model on the same five folds
        cv_scores = np.sqrt(-cross_val_score(model, X_train_trans, y_train_log, 
                                            scoring='neg_mean_squared_error', cv=kf))
        mean_cv_rmse = np.mean(cv_scores)

        # fit again using all the training rows
        model.fit(X_train_trans, y_train_log)
        fitted_models[name] = model

        # convert log prices back to dollars
        y_pred_log = model.predict(X_test_trans)
        y_pred = np.expm1(y_pred_log)

        # compare estimates with actual sales
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
        mae = mean_absolute_error(y_test_actual, y_pred)
        r2 = r2_score(y_test_actual, y_pred)
        mape = mean_absolute_percentage_error(y_test_actual, y_pred) * 100

        results.append({
            'Model': name,
            'CV RMSE (log)': round(mean_cv_rmse, 4),
            'Test RMSE ($)': round(rmse, 2),
            'Test MAE ($)': round(mae, 2),
            'Test R²': round(r2, 4),
            'Test MAPE (%)': round(mape, 2)
        })

    results_df = pd.DataFrame(results).sort_values(by='Test RMSE ($)').reset_index(drop=True)
    return results_df, fitted_models


# step 5: plot the results
def plot_results(results_df, fitted_models, X_test_trans, y_test, feature_names):
    """save the three charts in output_plots"""
    os.makedirs("output_plots", exist_ok=True)
    y_test_actual = y_test.values

    # compare RMSE and R² side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.barplot(data=results_df, x='Test RMSE ($)', y='Model', ax=axes[0], hue='Model', palette='Blues_r')
    axes[0].set_title('Model Comparison: RMSE ($) - Lower is Better')
    axes[0].set_xlabel('Root Mean Squared Error ($)')
    if axes[0].get_legend(): axes[0].get_legend().remove()

    sns.barplot(data=results_df, x='Test R²', y='Model', ax=axes[1], hue='Model', palette='Greens_r')
    axes[1].set_title('Model Comparison: R² Score - Higher is Better')
    axes[1].set_xlabel('Coefficient of Determination (R²)')
    axes[1].set_xlim(0, 1.0)
    if axes[1].get_legend(): axes[1].get_legend().remove()

    plt.tight_layout()
    plt.savefig("output_plots/model_performance_comparison.png", dpi=300)
    plt.close()

    # points above zero mean the estimate was too low
    best_model_name = results_df.iloc[0]['Model']
    best_model = fitted_models[best_model_name]
    
    y_pred_log = best_model.predict(X_test_trans)
    y_pred = np.expm1(y_pred_log)
    residuals = y_test_actual - y_pred

    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.5, color='#2b5c8f', edgecolors='k', linewidth=0.5)
    plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
    plt.title(f'Residual Analysis: {best_model_name}')
    plt.xlabel('Predicted SalePrice ($)')
    plt.ylabel('Residual Error ($)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig("output_plots/residual_plot.png", dpi=300)
    plt.close()

    # use a tree model for feature rankings even if Ridge wins
    tree_model_name = "Gradient Boosting Regressor" if "Gradient Boosting Regressor" in fitted_models else "Random Forest Regressor"
    if tree_model_name in fitted_models and hasattr(fitted_models[tree_model_name], 'feature_importances_'):
        importances = fitted_models[tree_model_name].feature_importances_
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False).head(15)

        plt.figure(figsize=(9, 6))
        sns.barplot(data=importance_df, x='Importance', y='Feature', hue='Feature', palette='viridis')
        plt.title(f'Top 15 Feature Importances ({tree_model_name})')
        plt.xlabel('Relative Feature Importance Score')
        if plt.gca().get_legend(): plt.gca().get_legend().remove()
        plt.tight_layout()
        plt.savefig("output_plots/feature_importance.png", dpi=300)
        plt.close()
        print("[STEP 5] Generated feature importance plot successfully.")

    print("[STEP 5] All visual dashboards exported to 'output_plots/' directory.")


# run the full KDD process
def main():
    print("=======================================================================")
    print(" AMES HOUSING REAL ESTATE PRICE PREDICTION - KDD DATA MINING PIPELINE ")
    print(" Course: COMP6140001 / Data Mining (BINUS University)")
    print("=======================================================================\n")
    
    # load the sales
    raw_df = load_data()
    # clean the records before splitting them
    X, y = preprocess_data(raw_df)
    
    # keep 20% of sales for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )
    print(f"Train split: {X_train.shape[0]} records | Holdout test split: {X_test.shape[0]} records")

    # give every model the same inputs
    X_train_trans, X_test_trans, feature_names, preprocessor = fit_transform_features(X_train, X_test)
    print(f"[STEP 3] Transformed numerical matrix shape: {X_train_trans.shape}")

    # run five rounds of cross validation per model
    results_df, fitted_models = train_and_evaluate_models(X_train_trans, X_test_trans, y_train, y_test, feature_names)
    
    print("\n" + "="*75)
    print(" FINAL MODEL PERFORMANCE SUMMARY ")
    print("="*75)
    print(results_df.to_string(index=False))
    print("="*75)
    
    # save the scores as a CSV
    results_df.to_csv("model_evaluation_metrics.csv", index=False)
    print("\nSaved evaluation matrix to 'model_evaluation_metrics.csv'.")

    # draw the charts from this run
    plot_results(results_df, fitted_models, X_test_trans, y_test, feature_names)
    print("\n[SUCCESS] KDD Process Execution Completed Cleanly!")

if __name__ == "__main__":
    main()
