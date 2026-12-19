![Ames Housing dashboard with the seven property inputs and five estimates](web/dashboard.png)

# Ames Housing

This project estimates historical sale prices in Ames, Iowa. The [dataset](https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset) covers 2,930 sales from 2006 to 2010. Prices are in dollars at the time of sale. The model does not adjust for inflation.

## Run locally

Download `AmesHousing.csv` from [Kaggle](https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset) and place it in `data/`. Kaggle lists the license as **Unknown**. Check usage permissions before reuse or redistribution. The current source tree omits the raw records. The checksum in `data/evaluation.json` identifies the file used for these results. Line endings can change the checksum.

Use Python 3.14 with uv. Run these commands from the repository root:

```sh
uv run --with-requirements requirements.txt python ames_price_prediction.py
uv run --with-requirements requirements.txt streamlit run streamlit/app.py
```

For the [React dashboard](web/README.md) use Node 22 and the instructions in `web/README.md`. Both apps load the same fitted pipelines from `.models/`. Train once after cloning and again when the training script, source data or Python environment changes. Only load trusted joblib files.

## What the form measures

The seven inputs came from the original Streamlit form: overall quality, above ground living area, basement area, year built, garage area, full bathrooms and neighborhood. The team chose the fields manually. This experiment does not establish that they are the best possible seven.

The original form supplied default values for 72 other columns. We compared three ways to estimate the price of the same validation homes. Mean validation RMSE for Gradient Boosting was:

| Training inputs | Inputs available for prediction | RMSE |
| --- | --- | ---: |
| 79 | All 79 recorded features with missing values imputed | $24,364 |
| 7 | The seven form fields | $30,094 |
| 79 | Seven form fields plus training medians and modes | $46,897 |

The app uses models trained on the seven fields a user supplies. The full record benchmark includes sale details that may be unavailable before a transaction. See [individual fold results](data/validation_folds.csv) for all five models and all three scenarios.

## How we evaluated the models

1. Reserve 586 sales for testing before any filtering. Use the remaining 2,344 for fivefold cross validation with seed 42.
2. Inside each training fold, exclude homes above 4,000 square feet that sold for less than $300,000. Keep all validation and test sales. In the full benchmark, fill missing frontage from the training neighborhood median or the overall training median.
3. Fit imputation, scaling and one hot encoding on each training fold. Fit the models on `log1p(SalePrice)` and convert estimates to dollars before scoring.
4. Choose the seven input model with the lowest mean validation RMSE. Refit all five on 2,342 eligible development records for the comparison view. Evaluate only the selected model on the test set.
5. Compare [validation scores](data/model_evaluation_metrics.csv) with the [final evaluation and run details](data/evaluation.json). Gradient Boosting won with a mean validation RMSE of $30,094. Across 586 test sales its MAE was $17,889 and RMSE was $33,123. Its R² was 0.8632 and MAPE was 9.89%.

The fifth validation fold had much larger errors for the linear models. RMSE gives large errors more weight. The earlier prototype used this dataset for model selection, so the revised test result is an internal estimate. Independent sales would provide a stronger check.

## Checks

After training, run `uv run --with-requirements requirements.txt python -m unittest discover -s tests`.

## Presentation and credits

[Open the presentation](https://ames-housing-defense-2026.vercel.app/). Its public demo compares saved predictions. Run the app locally to try other inputs.

Group 6 adapted the [original project](https://github.com/Steven-I/ames-housing-price-prediction). See [De Cock (2011)](https://doi.org/10.1080/10691898.2011.11889627) for the dataset and [scikit-learn](https://scikit-learn.org/stable/) for the regression estimators and preprocessing tools. AI assistance included code revisions, model runs, testing, UI development, slide drafting and language editing.
