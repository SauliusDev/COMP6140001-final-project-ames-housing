import unittest

import numpy as np
import pandas as pd

import ames_price_prediction as ames


class EvaluationTests(unittest.TestCase):
    def test_frontage_ignores_validation_values(self):
        train = pd.DataFrame({"Neighborhood": ["A", "A", "B"], "LotFrontage": [40, 60, 110]})
        other = pd.DataFrame({"Neighborhood": ["A", "A", "new"], "LotFrontage": [900, np.nan, np.nan]})
        _, filled = ames.fill_frontage(train, other)
        self.assertEqual(filled.LotFrontage.tolist(), [900, 50, 60])

    def test_validation_chooses_winner(self):
        folds = pd.read_csv(ames.DATA / "validation_folds.csv")
        self.assertEqual(len(folds), 75)
        self.assertTrue((folds.groupby(["Scenario", "Model"]).Fold.nunique() == 5).all())
        bundle = ames.load_bundle()
        winner = ames.rank(folds, "seven").Model.iloc[0]
        self.assertEqual(bundle["summary"]["scores"][0]["Model"], winner)
        for model in bundle["models"].values():
            self.assertEqual(list(model.feature_names_in_), ames.FEATURES)

    def test_holdout_includes_every_sale(self):
        X, y = ames.load_data()
        dev, test, prices, actual = ames.train_test_split(X, y, test_size=0.2, random_state=ames.SEED)
        self.assertEqual(len(test), 586)
        train, _ = ames.training_rows(dev, prices)
        bundle = ames.load_bundle()
        summary = bundle["summary"]
        self.assertEqual(len(summary["errors"]), len(test))
        winner = bundle["models"][summary["scores"][0]["Model"]]
        numeric = winner[0].named_transformers_["num"]
        self.assertEqual(numeric[-1].n_samples_seen_, len(train))
        predicted = winner.predict(test[ames.FEATURES])
        self.assertEqual(ames.metrics(actual, predicted), summary["test"])
