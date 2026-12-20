import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
)

cats = ["Shipping Mode", "Order Region", "Market", "Customer Segment"]
nums = ["Days", "Units", "Lines", "Units per day", "Priority mode"]
target = "Late_delivery_risk"
aliases = {
    "Days for shipment (scheduled)": "Days",
    "Order Item Quantity": "Units",
    "Order Id": "Order",
}


def prepare(raw, labeled=True):
    d = raw.rename(columns=aliases).copy()
    if d.columns.duplicated().any():
        raise ValueError("Ambiguous headers. Use one column per field.")
    fields = cats + ["Days", "Units"] + ([target] if labeled else [])
    missing = set(fields) - set(d)
    if missing:
        raise ValueError("Missing columns — " + ", ".join(sorted(missing)))
    grouped = "Order" in d
    if not grouped:
        d["Order"] = np.arange(1, len(d) + 1)
    for c in cats + ["Order"]:
        d[c] = d[c].astype("string").str.strip().replace("", pd.NA)
    for c in fields[4:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    valid = d[fields + ["Order"]].notna().all(axis=1)
    valid &= d.Days.between(0, 365) & d.Units.between(1, 1000000) & (d.Units % 1 == 0)
    if labeled:
        valid &= d[target].isin([0, 1])
    fixed = [c for c in fields if c != "Units"]
    bad = d.groupby("Order")[fixed].nunique().gt(1).any(axis=1)
    good = d[
        valid & ~d.Order.isin(d.loc[~valid, "Order"]) & ~d.Order.isin(bad[bad].index)
    ]
    if good.empty:
        raise ValueError(
            "No consistent records with valid schedules, quantities and required fields."
        )
    g = good.groupby("Order", sort=False)
    a = g[fixed].first()
    a["Units"] = g.Units.sum()
    a["Lines"] = g.size()
    a["Units per day"] = a.Units / a.Days.clip(lower=1)
    a["Priority mode"] = (
        a["Shipping Mode"].str.contains("first|same|express", case=False).astype(int)
    )
    return a, f"{len(raw):,} input rows · {len(raw)-len(good):,} excluded rows · " + (
        "grouped by Order Id" if grouped else "row-level proxy only, no Order Id"
    )


def train(raw):
    a, audit = prepare(raw)
    if a[target].nunique() != 2 or a[target].value_counts().min() < 10:
        raise ValueError("Need at least 10 valid records per outcome.")
    # The tree models use dense arrays. Reject likely identifier columns before encoding.
    if len(a) * (sum(a[c].nunique() for c in cats) + len(nums)) > 12_000_000:
        raise ValueError(
            "Too many rows or categories for this demo. Check for IDs in category fields or use a smaller sample."
        )
    tr, te = train_test_split(a, test_size=0.2, stratify=a[target], random_state=42)
    enc = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
            ("num", StandardScaler(), nums),
        ],
        verbose_feature_names_out=False,
    )
    x = enc.fit_transform(tr)
    z = enc.transform(te)
    models = {
        "Logistic": LogisticRegression(max_iter=500),
        "Forest": RandomForestClassifier(
            n_estimators=60,
            min_samples_leaf=15,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
        ),
        "Boosting": HistGradientBoostingClassifier(max_iter=70, random_state=42),
    }
    scores = {}
    for name, m in models.items():
        m.fit(x, tr[target])
        scores[name] = m.predict_proba(z)[:, 1]
    return a, audit, te, enc, models["Logistic"], scores


def evaluate(y, scores, t):
    rows = []
    for name, p in scores.items():
        pred = p >= t
        rows.append(
            [
                name,
                roc_auc_score(y, p),
                brier_score_loss(y, p),
                *[
                    f(y, pred, zero_division=0)
                    for f in (precision_score, recall_score, f1_score)
                ],
                *confusion_matrix(y, pred, labels=[0, 1]).ravel(),
            ]
        )
    return pd.DataFrame(
        rows, columns="Model AUC Brier Precision Recall F1 TN FP FN TP".split()
    ).set_index("Model")


def classify(p, t):
    return np.where(p >= t, "High", np.where(p >= t / 2, "Medium", "Low"))
