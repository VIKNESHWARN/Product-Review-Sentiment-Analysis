import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from sentiment import clean_text, load_reviews, split_reviews, predict_review

BASE = Path(__file__).resolve().parents[1]


class ReviewTests(unittest.TestCase):
    def test_cleaner(self):
        self.assertEqual(clean_text("<b>NOT good!</b>  I don't like it."), "not good i don't like it")

    def test_clean_missing_duplicate_conflict(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "test.csv"
            pd.DataFrame({"review": ["Good!", "good", "Bad", "Mixed", "mixed!", None, "  "],
                          "sentiment": [1, 1, 0, 1, 0, 0, 1]}).to_csv(path, index=False)
            cleaned, audit = load_reviews(path)
            self.assertEqual(set(cleaned["clean_review"]), {"good", "bad"})
            self.assertEqual(audit["duplicate_rows_removed"], 1)
            self.assertEqual(audit["conflicting_rows_removed"], 2)
            self.assertEqual(audit["missing_rows"], 1)

    def test_dataset_split(self):
        data, audit = load_reviews(BASE / "data/reviews.csv")
        train, test = split_reviews(data)
        self.assertEqual(audit["raw_rows"], 1000)
        self.assertEqual(len(data), len(train) + len(test))
        self.assertFalse(set(train.clean_review) & set(test.clean_review))

    def test_saved_model(self):
        model = joblib.load(BASE / "model/sentiment_model.joblib")
        self.assertEqual(predict_review(model, "This product is excellent and works perfectly.")[0], "Positive")
        self.assertEqual(predict_review(model, "Poor quality and a complete waste of money.")[0], "Negative")
        with self.assertRaises(ValueError):
            predict_review(model, " ")
        with self.assertRaises(ValueError):
            predict_review(model, "zzzzqqqxxxxv")
        metrics = json.loads((BASE / "outputs/metrics.json").read_text())
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), metrics["test_rows"])


if __name__ == "__main__":
    unittest.main()
