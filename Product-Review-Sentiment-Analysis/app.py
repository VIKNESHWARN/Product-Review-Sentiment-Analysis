"""Run the trained sentiment classifier in an interactive terminal."""
from pathlib import Path
import argparse
import joblib

from sentiment import predict_review


def show_prediction(model, review):
    try:
        label, probability = predict_review(model, review)
        print(f"Sentiment: {label}")
        print(f"Model probability: {probability:.1%} (not calibrated confidence)")
    except ValueError as error:
        print(f"Invalid input: {error}")


def main():
    parser = argparse.ArgumentParser(description="Predict product review sentiment")
    parser.add_argument("--review", help="Classify one review and exit")
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "model" / "sentiment_model.joblib"
    if not path.exists():
        print("Model not found. Run python train.py first.")
        return
    # Only load this locally generated model or another trusted model file.
    model = joblib.load(path)
    if args.review is not None:
        show_prediction(model, args.review)
        return
    print("=" * 54)
    print("      PRODUCT REVIEW SENTIMENT CLASSIFIER")
    print("=" * 54)
    print("Enter an English product review (or type exit to quit).")
    while True:
        try:
            review = input("\nReview: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if review.strip().lower() == "exit":
            print("Goodbye!")
            break
        show_prediction(model, review)


if __name__ == "__main__":
    main()
