"""Проверки согласованного разбиения и прогноза с погодой."""

import unittest
from unittest.mock import Mock

import numpy as np

from data_loading import load_prepared_data
from features import TARGET_COLUMN, WEATHER_COLUMNS, build_features, is_day_off
from modeling_utils import split_by_date
from train import MODEL_PARAMS, fit_model, predict_demand


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_prepared_data()
        cls.operating = cls.data.loc[cls.data["Functioning Day"].eq("Yes")]

    def test_split_keeps_dates_together(self):
        dates = self.operating["Date"]
        rows = split_by_date(dates, is_day_off(self.operating))
        train, validation, test = [set(dates.loc[part]) for part in rows]

        self.assertEqual([len(part) for part in (train, validation, test)], [211, 71, 71])
        self.assertTrue(train.isdisjoint(validation))
        self.assertTrue(train.isdisjoint(test))
        self.assertTrue(validation.isdisjoint(test))
        self.assertEqual(train | validation | test, set(dates))

    def test_split_keeps_share_of_days_off(self):
        dates = self.operating["Date"]
        day_off = is_day_off(self.operating)
        share = day_off.groupby(dates).first().mean()

        for part in split_by_date(dates, day_off):
            part_share = day_off.loc[part].groupby(dates.loc[part]).first().mean()
            self.assertAlmostEqual(part_share, share, delta=0.01)

    def test_feature_schema_is_fixed_for_forecast_without_target(self):
        inputs = self.operating[["Date", "Hour", "Holiday", *WEATHER_COLUMNS]]
        full = build_features(self.operating)
        one_hour = build_features(inputs.iloc[[0]])

        self.assertNotIn(TARGET_COLUMN, full)
        self.assertTrue(full.iloc[[0]].equals(one_hour))

    def test_weather_features_preserve_rainfall_and_mark_missing_humidity(self):
        data = self.operating.iloc[:2].assign(**{
            "Rainfall(mm)": [0.0, 3.4],
            "Humidity(%)": [0, 67],
        })
        features = build_features(data)

        self.assertEqual(features["Rainfall(mm)"].tolist(), [0.0, 3.4])
        self.assertEqual(features["IsRainy"].tolist(), [0, 1])
        self.assertTrue(np.isnan(features["Humidity(%)"].iloc[0]))
        self.assertEqual(features["Humidity(%)"].iloc[1], 67)

    def test_tree_models_are_available_and_reproducible(self):
        for model_name in ("DecisionTree", "RandomForest"):
            self.assertEqual(MODEL_PARAMS[model_name]["random_state"], 42)

        with self.assertRaisesRegex(ValueError, "Неизвестная модель"):
            fit_model(self.operating, "UnknownModel")

    def test_predict_clips_negative_values_and_skips_closed_hours(self):
        columns = ["Date", "Hour", "Holiday", "Functioning Day", *WEATHER_COLUMNS]
        closed = self.data.loc[self.data["Functioning Day"].eq("No"), columns].index[0]
        hours = self.data.loc[[self.operating.index[0], closed, self.operating.index[1]], columns]
        model = Mock()
        model.predict.return_value = np.array([-4.0, 15.0])

        result = predict_demand(model, hours)

        self.assertEqual(result.index.tolist(), hours.index.tolist())
        self.assertEqual(result.tolist(), [0.0, 0.0, 15.0])
        self.assertEqual(len(model.predict.call_args.args[0]), 2)


if __name__ == "__main__":
    unittest.main()
