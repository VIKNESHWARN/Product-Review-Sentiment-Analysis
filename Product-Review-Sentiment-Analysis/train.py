"""Train, evaluate and save the review classifier."""
from pathlib import Path
import joblib

from sentiment import (load_reviews, split_reviews, train_model, evaluate_model,
                       predict_examples, save_results, draw_dashboard)

BASE = Path(__file__).resolve().parent


def main():
    data, audit = load_reviews(BASE / "data" / "reviews.csv")
    train, test = split_reviews(data)
    model, cv_f1, best_c = train_model(train)
    metrics, detail, predictions = evaluate_model(model, train, test, audit, cv_f1, best_c)
    examples = predict_examples(model, data)
    output = BASE / "outputs"
    save_results(metrics, detail, predictions, examples, output)
    draw_dashboard(metrics, examples, output)
    model_dir = BASE / "model"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "sentiment_model.joblib", compress=3)
    print("\nModel and evaluation files saved successfully.")


if __name__ == "__main__":
    main()
