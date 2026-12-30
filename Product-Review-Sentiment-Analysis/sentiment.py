"""Week 3: binary product-review sentiment classification."""
# %% 1. Libraries and settings
from pathlib import Path
import html
import re
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import sklearn
import joblib

RANDOM_STATE = 42
LABELS = {0: "Negative", 1: "Positive"}
EXAMPLES = [
    "The headphones are excellent and the battery lasts all day.",
    "The phone stopped working and the sound quality is terrible.",
    "I love this durable charger; it works perfectly.",
    "Poor quality and a complete waste of money."
]


# %% 2. Load and clean the text
def clean_text(value):
    """Normalize case, HTML, punctuation, and whitespace; retain negation words."""
    text = html.unescape(str(value)).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("’", "'")
    # Retain apostrophes, so words such as don't and isn't keep their meaning.
    text = re.sub(r"[^a-z0-9'\s]+", " ", text)
    return " ".join(text.split())


def load_reviews(path):
    data = pd.read_csv(path)
    audit = {"raw_rows": int(len(data)),
             "missing_rows": int(data[["review", "sentiment"]].isna().any(axis=1).sum())}
    data = data.dropna(subset=["review", "sentiment"]).copy()
    data["sentiment"] = pd.to_numeric(data["sentiment"], errors="coerce")
    data = data[data["sentiment"].isin([0, 1])].copy()
    data["clean_review"] = data["review"].map(clean_text)
    data = data[data["clean_review"].str.contains(r"[a-z0-9]", regex=True)].copy()
    audit["invalid_or_empty_rows"] = audit["raw_rows"] - audit["missing_rows"] - len(data)

    # Prevent identical normalized sentences from leaking between train and test.
    conflicting = data.groupby("clean_review")["sentiment"].nunique()
    conflicting = conflicting[conflicting > 1].index
    audit["conflicting_rows_removed"] = int(data["clean_review"].isin(conflicting).sum())
    data = data[~data["clean_review"].isin(conflicting)]
    before = len(data)
    data = data.drop_duplicates(subset="clean_review").copy()
    audit["duplicate_rows_removed"] = before - len(data)
    data["sentiment"] = data["sentiment"].astype(int)
    audit["clean_rows"] = len(data)
    audit["negative_rows"] = int((data["sentiment"] == 0).sum())
    audit["positive_rows"] = int((data["sentiment"] == 1).sum())
    if data["sentiment"].nunique() != 2:
        raise ValueError("Both positive and negative reviews are required.")
    return data.reset_index(drop=True), audit


# %% 3. Split training and testing data
def split_reviews(data):
    train, test = train_test_split(
        data, test_size=0.20, random_state=RANDOM_STATE,
        stratify=data["sentiment"]
    )
    assert not set(train["clean_review"]) & set(test["clean_review"])
    return train, test


# %% 4. Convert text to TF-IDF features and train a model
def train_model(train):
    # Pipeline fits the vocabulary only on training rows, inside each CV fold.
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1500, random_state=RANDOM_STATE))
    ])
    # Choose regularization using training data only. The final test set is untouched.
    search = GridSearchCV(
        model, {"classifier__C": [0.5, 1.0, 2.0, 5.0, 10.0]},
        scoring="f1", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1
    )
    search.fit(train["clean_review"], train["sentiment"])
    return search.best_estimator_, float(search.best_score_), float(search.best_params_["classifier__C"])


# %% 5. Evaluate the held-out test set
def evaluate_model(model, train, test, audit, cv_f1, best_c):
    y_true = test["sentiment"]
    y_pred = model.predict(test["clean_review"])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    assert cm.sum() == len(test)
    assert np.isclose(np.trace(cm) / cm.sum(), accuracy_score(y_true, y_pred))
    metrics = {
        **audit, "train_rows": len(train), "test_rows": len(test),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "training_cv_f1": cv_f1, "best_C": best_c,
        "confusion_matrix": cm.tolist(),
        "tfidf_features": len(model.named_steps["tfidf"].get_feature_names_out()),
        "scikit_learn_version": sklearn.__version__
    }
    detail = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["Negative", "Positive"],
        digits=4, zero_division=0
    )
    predictions = test[["review", "sentiment"]].copy()
    predictions["actual"] = predictions["sentiment"].map(LABELS)
    predictions["predicted"] = pd.Series(y_pred, index=predictions.index).map(LABELS)
    predictions["correct"] = predictions["actual"] == predictions["predicted"]
    predictions = predictions.drop(columns="sentiment")
    return metrics, detail, predictions


# %% 6. Classify new reviews
def predict_review(model, review):
    cleaned = clean_text(review)
    if not re.search(r"[a-z0-9]", cleaned):
        raise ValueError("Enter a non-empty English product review.")
    if model.named_steps["tfidf"].transform([cleaned]).nnz == 0:
        raise ValueError("No recognized words. Please enter a more descriptive English review.")
    label = int(model.predict([cleaned])[0])
    probs = model.predict_proba([cleaned])[0]
    classes = model.named_steps["classifier"].classes_
    score = float(probs[np.where(classes == label)[0][0]])
    return LABELS[label], score


def predict_examples(model, data):
    # These examples are authored for demonstration, not taken from the dataset.
    assert all(clean_text(review) not in set(data["clean_review"]) for review in EXAMPLES)
    results = []
    intended_labels = ["Positive", "Negative", "Positive", "Negative"]
    for review, intended in zip(EXAMPLES, intended_labels):
        label, score = predict_review(model, review)
        results.append({"review": review, "intended": intended, "prediction": label,
                        "model_probability": score, "matches_intent": label == intended})
    return pd.DataFrame(results)


# %% 7. Export results and create visualizations
def save_results(metrics, detail, predictions, examples, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    examples.to_csv(output / "example_predictions.csv", index=False, float_format="%.4f")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = (
        "PRODUCT REVIEW SENTIMENT ANALYSIS\n"
        f"Raw reviews: {metrics['raw_rows']}\n"
        f"Clean unique reviews: {metrics['clean_rows']}\n"
        f"Train / test: {metrics['train_rows']} / {metrics['test_rows']}\n"
        f"Accuracy: {metrics['accuracy']:.2%}\n"
        f"Positive-class F1: {metrics['f1_positive']:.4f}\n"
        f"Macro F1: {metrics['f1_macro']:.4f}\n"
        f"Training-only mean CV F1: {metrics['training_cv_f1']:.4f}\n"
        f"Selected logistic regression C: {metrics['best_C']}\n\n"
        "Held-out classification report:\n" + detail +
        "\nNew review predictions (model probabilities are not calibrated confidence):\n" +
        examples.to_string(index=False) + "\n"
    )
    (output / "evaluation_report.txt").write_text(report, encoding="utf-8")
    print(report)


def draw_dashboard(metrics, examples, output):
    """Generate the shareable dashboard from actual model outputs."""
    from matplotlib.patches import FancyBboxPatch
    from textwrap import fill

    output = Path(output)
    navy, teal, gold, muted = "#17364d", "#147d86", "#d99535", "#526678"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 10), facecolor="#f4f7fa")
    fig.text(.055, .946, "PRODUCT REVIEW SENTIMENT ANALYSIS", fontsize=25,
             color=navy, weight="bold")
    fig.text(.055, .907, "Binary NLP classification  |  TF-IDF + Logistic Regression  |  UCI Amazon reviews",
             fontsize=13, color=muted)

    kpis = [
        ("HELD-OUT ACCURACY", f"{metrics['accuracy']:.1%}"),
        ("POSITIVE-CLASS F1", f"{metrics['f1_positive']:.3f}"),
        ("TRAINING REVIEWS", f"{metrics['train_rows']:,}"),
        ("TEST REVIEWS", f"{metrics['test_rows']:,}")
    ]
    for x, (title, value) in zip([.055, .285, .515, .745], kpis):
        fig.add_artist(FancyBboxPatch((x, .787), .20, .084, boxstyle="round,pad=0.009",
                                     facecolor="white", edgecolor="#dce5ed",
                                     transform=fig.transFigure))
        fig.text(x+.012, .844, title, color=muted, fontsize=10, weight="medium")
        fig.text(x+.012, .798, value, color=navy, fontsize=24, weight="bold")

    # Confusion matrix: rows are actual classes, columns predicted classes.
    ax = fig.add_axes([.080,.402,.38,.317], facecolor="white")
    cm = np.array(metrics["confusion_matrix"])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(),1))
    ax.set_xticks([0,1], ["Negative", "Positive"])
    ax.set_yticks([0,1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted sentiment", labelpad=10)
    ax.set_ylabel("Actual sentiment", labelpad=10)
    ax.set_title("CONFUSION MATRIX · TEST SET", fontsize=12, weight="bold", color=navy, pad=18)
    for r in range(2):
        for c in range(2):
            ax.text(c,r,str(cm[r,c]),ha="center",va="center",fontsize=24,weight="bold",
                    color="white" if cm[r,c]>cm.max()*.55 else navy)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)

    # Class balance after data cleaning.
    ax2 = fig.add_axes([.555,.42,.38,.285], facecolor="#f4f7fa")
    values=[metrics["negative_rows"], metrics["positive_rows"]]
    bars=ax2.barh(["Negative", "Positive"],values,color=[gold,teal],height=.5)
    ax2.invert_yaxis()
    ax2.bar_label(bars, labels=[str(n) for n in values], padding=6, color=navy, weight="bold")
    ax2.set_xlim(0,max(values)*1.18)
    ax2.set_xlabel("Unique reviews")
    ax2.set_title("CLEAN DATASET · CLASS BALANCE",fontsize=12,weight="bold",color=navy, pad=15)
    ax2.grid(axis="x",alpha=.15)
    ax2.set_axisbelow(True)

    fig.text(.055,.298,"PREDICTIONS ON NEW REVIEWS", color=navy, fontsize=13, weight="bold")
    fig.text(.065,.265,"Review",color=muted,fontsize=9,weight="bold")
    fig.text(.665,.265,"Intended",color=muted,fontsize=9,weight="bold")
    fig.text(.765,.265,"Predicted",color=muted,fontsize=9,weight="bold")
    fig.text(.935,.265,"Model probability",color=muted,fontsize=9,weight="bold",ha="right")
    y=.226
    for _, row in examples.iterrows():
        fig.text(.065,y,fill(row["review"],width=94),fontsize=11.2,color=navy,va="center")
        fig.text(.665,y,row["intended"],fontsize=10.5,color=muted,va="center")
        matched = bool(row["matches_intent"])
        fig.text(.765,y,row["prediction"] + ("" if matched else " (miss)"),
                 fontsize=10.5,weight="bold",
                 color=(teal if row["prediction"]=="Positive" else "#b45b21") if matched else "#b42318",va="center")
        fig.text(.935,y,f"{row['model_probability']:.0%}",fontsize=11.5,color=muted,ha="right",va="center")
        fig.add_artist(plt.Line2D([.055,.945],[y-.022,y-.022],transform=fig.transFigure,color="#dce5ed",lw=.8))
        y-=.043
    fig.text(.055,.052,"The highlighted miss demonstrates that the model can misunderstand negative language.",fontsize=9.3,color="#b42318")
    fig.text(.055,.025,"Source: UCI Sentiment Labelled Sentences (Kotzias, 2015) · Amazon subset · CC BY 4.0. Model probabilities are not calibrated confidence.",
             fontsize=8.8,color=muted)
    fig.savefig(output / "sentiment_dashboard.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
