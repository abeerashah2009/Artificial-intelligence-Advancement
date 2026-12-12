import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("data/tickets.csv").drop_duplicates("text").reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["category"], test_size=0.2,
    stratify=df["category"], random_state=42
)

model = joblib.load("models/ticket_clf.joblib")
pred = model.predict(X_test)

balanced = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)),
    ("clf", LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=2000
    )),
])
balanced.fit(X_train, y_train)
balanced_pred = balanced.predict(X_test)

print("Account recall comparison:")
print(f"  Without balanced: {recall_score(y_test, pred, labels=['account'], average=None)[0]:.3f}")
print(f"  With balanced   : {recall_score(y_test, balanced_pred, labels=['account'], average=None)[0]:.3f}")

errors = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "pred": pred
})
errors = errors[errors["true"] != errors["pred"]]

print(f"\nAll misclassified tickets: {len(errors)}")
for _, r in errors.iterrows():
    print(f"\n[{r['true']} -> {r['pred']}] {r['text']}")
