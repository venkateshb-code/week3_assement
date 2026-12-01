"""
Task 1 - Data Audit and Model Evaluation
Run: python task1_data_audit.py
Outputs: tickets_clean.csv and task1_report.txt in this folder.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
RAW_FILE = HERE / "tickets_raw.csv"
CLEAN_FILE = HERE / "tickets_clean.csv"
REPORT_FILE = HERE / "task1_report.txt"
LABELS = ["Billing", "Technical", "Account"]

def main():
    df = pd.read_csv(RAW_FILE)
    before_rows = len(df)
    missing_pct = (df.isna().mean() * 100).round(2)
    missing_cells_before = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    category_balance = df["category"].fillna("MISSING").astype(str).str.strip().str.title().value_counts()

    # Normalize casing/whitespace before duplicate removal.
    df["ticket_text"] = df["ticket_text"].fillna("").astype(str).str.strip()
    df["category"] = df["category"].fillna("").astype(str).str.strip().str.title()
    df["ticket_text"] = df["ticket_text"].str.replace(r"\s+", " ", regex=True)
    df = df[(df["ticket_text"] != "") & (df["category"].isin(LABELS))]
    df = df.drop_duplicates(subset=["ticket_text", "category"]).reset_index(drop=True)
    clean_df = df.copy()
    clean_df.to_csv(CLEAN_FILE, index=False)

    X_train, X_test, y_train, y_test = train_test_split(
        clean_df["ticket_text"], clean_df["category"],
        test_size=0.20, random_state=42, stratify=clean_df["category"]
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Baseline: always predict the most common training category.
    majority = y_train.value_counts().idxmax()
    baseline_pred = [majority] * len(y_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train_vec, y_train)
    model_pred = model.predict(X_test_vec)

    def metrics(y_true, pred):
        return (accuracy_score(y_true, pred),
                f1_score(y_true, pred, average="macro", zero_division=0),
                confusion_matrix(y_true, pred, labels=LABELS))

    b_acc, b_f1, b_cm = metrics(y_test, baseline_pred)
    m_acc, m_f1, m_cm = metrics(y_test, model_pred)

    errors = []
    for text, actual, predicted in zip(X_test.tolist(), y_test.tolist(), model_pred):
        if actual != predicted:
            errors.append((text, actual, predicted))
    # If this small synthetic set has no errors, show the three lowest-confidence examples.
    if not errors:
        probs = model.predict_proba(X_test_vec)
        ranked = sorted(zip(X_test.tolist(), y_test.tolist(), model_pred, probs.max(axis=1)),
                        key=lambda x: x[3])[:3]
        error_lines = ["No misclassified tickets in this split. Three lowest-confidence examples:"]
        error_lines += [f"- {t!r} | actual={a} | predicted={p} | confidence={c:.3f}" for t,a,p,c in ranked]
    else:
        error_lines = ["Three misclassified tickets (or all available, if fewer):"]
        for t, a, p in errors[:3]:
            error_lines.append(f"- {t!r} | actual={a} | predicted={p} | reason: overlapping vocabulary or limited training examples.")

    # Unsupervised clustering on all clean TF-IDF vectors, without using labels for fitting.
    all_vec = vectorizer.fit_transform(clean_df["ticket_text"])
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = km.fit_predict(all_vec)
    cluster_summary = pd.crosstab(pd.Series(clusters, name="Cluster"),
                                  clean_df["category"], normalize="index").round(2)

    report = [
        "TASK 1 - DATA AUDIT AND MODEL EVALUATION",
        f"Rows before cleaning: {before_rows}",
        f"Rows after cleaning: {len(clean_df)}",
        f"Rows removed: {before_rows - len(clean_df)}",
        f"Exact duplicate rows detected before cleaning: {duplicate_count}",
        "Missing percentage by column:",
        missing_pct.to_string(),
        "Category balance before cleaning (case-normalized):",
        category_balance.to_string(),
        "",
        "BEFORE / AFTER SUMMARY",
        f"Before: {before_rows} rows, {missing_cells_before} missing cells, {duplicate_count} exact duplicate rows.",
        f"After: {len(clean_df)} complete, normalized, unique rows.",
        "",
        f"BASELINE (always predict {majority})",
        f"Accuracy: {b_acc:.3f} | Macro F1: {b_f1:.3f}",
        str(b_cm),
        "",
        "TF-IDF + LOGISTIC REGRESSION",
        f"Accuracy: {m_acc:.3f} | Macro F1: {m_f1:.3f}",
        f"Confusion matrix labels={LABELS}:",
        str(m_cm),
        "",
        *error_lines,
        "",
        "KMEANS CLUSTER MIX (row percentages; labels were not used to fit KMeans):",
        cluster_summary.to_string(),
        "Interpretation: clusters often group tickets by repeated words and topic vocabulary.",
        "They may broadly align with Billing, Technical, and Account, but cluster IDs have no inherent meaning.",
        "Mixed rows show that unsupervised clusters do not necessarily reproduce the business labels.",
    ]
    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nSaved: {CLEAN_FILE.name}, {REPORT_FILE.name}")

if __name__ == "__main__":
    main()
