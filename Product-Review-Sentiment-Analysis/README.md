# Product Review Sentiment Analysis

![Sentiment analysis dashboard](outputs/sentiment_dashboard.png)

A binary machine learning application that classifies an English product review as **Positive** or **Negative** using Python and Scikit-learn. This is a Week 3 AI/ML internship educational project; it uses a real, labelled Amazon product-review dataset published through UCI.

## Results

The metrics below were computed on an untouched, stratified held-out test set—not on the training data.

| Metric | Result |
|---|---:|
| Raw dataset | 1,000 labelled review sentences |
| Unique usable reviews after cleaning | 983 |
| Training examples | 786 |
| Test examples | 197 |
| Accuracy | 82.74% (163/197 correct) |
| Positive-class F1 | 0.8350 |
| Macro F1 | 0.8271 |
| Training-only cross-validation F1 | 0.8009 |

### Confusion matrix (test set)

Rows = actual labels; columns = predicted labels.

| Actual / predicted | Negative | Positive |
|---|---:|---:|
| Negative | 77 | 22 |
| Positive | 12 | 86 |

The model correctly predicted 163 reviews and made 34 errors. The new-review demonstration also includes a negative sentence that the model incorrectly classified as positive; the dashboard explicitly highlights this limitation rather than hiding the error.

## Assignment workflow

1. **Load the CSV:** Pandas loads the original 1,000 Amazon product-review sentences.
2. **Clean the text:** Handle missing/invalid values, normalize HTML, case and punctuation, and remove exact normalized duplicates. Preserve negation words.
3. **Split training and testing data:** Stratified 80/20 split, seed 42. Duplicate normalized reviews cannot appear across both splits.
4. **Convert text to numbers:** TF-IDF represents unigrams and bigrams as numeric vectors; fit the vocabulary only on training data (in each CV fold).
5. **Train:** Logistic Regression classifies text. Five-fold cross-validation on training data chooses the regularization parameter C.
6. **Evaluate:** On the held-out test set, calculate accuracy, positive-class F1, macro F1, precision, recall, and confusion matrix.
7. **Predict:** The interactive application uses the trained model to classify new reviews.

## Tools

Python 3.11+, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib; Google Colab notebook included.

## Folder structure

```text
Product-Review-Sentiment-Analysis/
├── app.py                    # Interactive prediction application
├── train.py                  # Model training and evaluation
├── sentiment.py              # Reusable data and ML functions
├── Sentiment_Analysis.ipynb   # Google Colab / Jupyter notebook
├── requirements.txt
├── README.md
├── DATA_SOURCE.md
├── LINKEDIN_DRAFT.md
├── data/
│   └── reviews.csv
├── model/
│   └── sentiment_model.joblib
├── outputs/
│   ├── sentiment_dashboard.png
│   ├── metrics.json
│   ├── evaluation_report.txt
│   ├── test_predictions.csv
│   └── example_predictions.csv
└── tests/
    └── test_sentiment.py
```

## Run locally (VS Code)

Extract the project ZIP, open the inner project folder in VS Code, and open its terminal.

```bash
python -m pip install -r requirements.txt
python train.py
python app.py
```

Enter any English product review when prompted. Type `exit` to close the application.

To predict a single review:

```bash
python app.py --review "This product is excellent and works perfectly."
```

The bundled model was produced with Scikit-learn 1.8.0. Retrain using the script if the model library version changes. Never load an untrusted joblib/pickle model.

## Run in Google Colab

1. Open https://colab.research.google.com/.
2. Select **File → Upload notebook**, then select `Sentiment_Analysis.ipynb`.
3. In the left **Files** pane, upload the complete original `Product-Review-Sentiment-Analysis.zip` into the Colab session root (`/content`).
4. Select **Runtime → Run all**. The first cell extracts the ZIP and finds the dataset. The notebook contains the complete training and prediction code. It retrains using the installed Scikit-learn version; minor metric variation is possible between versions.
5. Try the final interactive section by entering your own review.

The Colab environment already normally includes these libraries; if missing, run `%pip install pandas numpy scikit-learn matplotlib joblib` in a separate cell. The tested local environment used the versions listed in the generated metrics file and requirements. The Colab workflow was tested locally using the same extraction and training steps, not on a live Colab session.

## Why these concepts matter

- **NLP (Natural Language Processing):** Enables a computer to process human language.
- **TF-IDF:** Term Frequency–Inverse Document Frequency; converts words into numbers, weighting terms by importance across documents.
- **Logistic Regression:** A classification algorithm that estimates the probability of a label.
- **Accuracy:** Correct predictions divided by total predictions.
- **F1-score:** Harmonic mean of precision and recall. Here positive-class F1 uses Positive as the target class; macro F1 averages F1 for both labels.
- **Data leakage:** Avoid fitting the vectorizer to test text or allowing duplicate text across train/test.

## Limitations

The small, balanced dataset focuses on historical Amazon cell-product reviews, deliberately selected for clear positive/negative sentiment. The model does not support a neutral class and may misclassify sarcasm, mixed sentiment, unfamiliar wording, or other domains. The model's estimated probabilities are not calibrated confidence levels. No product decisions should depend solely on this output.

## Dataset attribution

[UCI Machine Learning Repository – Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) (Kotzias, 2015), Amazon subset. Licensed CC BY 4.0. See [DATA_SOURCE.md](DATA_SOURCE.md) for provenance and citation.

## Submission and learning

Upload the project contents (not the ZIP itself) to a GitHub repository. Include the generated dashboard image in a LinkedIn post and use the repository URL. The optional post draft is included.

This implementation was prepared with AI assistance for later review. No tutorial implementation was copied. Review the code and run it yourself; confirm your internship's AI-assistance rules before submission.
