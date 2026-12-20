import streamlit as st
import numpy as np
import pandas as pd
from risk import cats, nums, target, aliases, prepare, classify, evaluate, train
from io import BytesIO
from threadpoolctl import threadpool_limits

st.set_page_config(page_title="APL • Dispatch review", layout="wide")
st.caption("APL LOGISTICS   /   OPERATIONS RESEARCH")
st.title("Late delivery risk")
st.write("Review potential delays before dispatch. Estimates support human review.")


def read(f):
    # Only parse booking features and the outcome. Preserve leading zeros in order IDs.
    allowed = set(cats + ["Order", "Days", "Units", target]) | set(aliases)
    options = dict(
        usecols=lambda c: c in allowed,
        low_memory=False,
        dtype={"Order Id": "string", "Order": "string"},
    )
    try:
        return pd.read_csv(BytesIO(f.getvalue()), **options)
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(f.getvalue()), encoding="latin1", **options)


@st.cache_resource(max_entries=1)
def demo():
    r = np.random.default_rng(42)
    n = 1200
    days = r.choice([0, 1, 2, 4], n)
    return pd.DataFrame(
        {
            "Order Id": np.arange(n),
            "Days": days,
            "Units": r.integers(1, 9, n),
            cats[0]: np.array(
                ["Same Day", "First Class", "Second Class", "", "Standard Class"]
            )[days],
            cats[1]: r.choice(["North", "South", "West"], n),
            "Market": "Demo",
            cats[3]: r.choice(["Corporate", "Consumer"], n),
            target: r.binomial(1, 0.75 - 0.12 * days),
        }
    )


def fit(d):
    with threadpool_limits(limits=2):
        return train(d)


s = st.sidebar
source = s.radio("History", ["Synthetic demo", "Upload history"])
fake = source == "Synthetic demo"
if fake:
    st.warning("Synthetic demonstration only. All figures are simulated.")
    if "example" not in st.session_state:
        st.session_state.example = fit(demo())
    result = st.session_state.example
else:
    s.warning(
        "Upload only authorized, de-identified files. Run locally for private data."
    )
    f = s.file_uploader("Historical CSV with Late_delivery_risk", type="csv")
    if not f:
        st.info(
            "Upload labeled history to train three models. Remove personal details first."
        )
        st.stop()
    try:
        if st.session_state.get("fid") != f.file_id:
            with st.spinner("Training models…"):
                st.session_state.result = fit(read(f))
                st.session_state.fid = f.file_id
        result = st.session_state.result
    except ValueError as e:
        st.error(str(e))
        st.stop()
a, audit, te, enc, model, scores = result
s.caption(audit)
t = s.slider("High risk cutoff", 0.1, 0.95, 0.65, 0.05)
s.caption(f"Medium starts at {t/2:.1%}. Lower scores are low risk.")
batch = None if fake else s.file_uploader("Optional upcoming orders CSV", type="csv")
if batch:
    try:
        q, msg = prepare(read(batch), False)
        st.caption(msg)
        for c in cats:
            if (~q[c].isin(a[c])).any():
                st.warning("Unseen values in " + c + " may reduce reliability.")
    except ValueError as e:
        st.error(str(e))
        st.stop()
else:
    q = te.drop(columns=target).copy()
st.caption(
    ("Upcoming shipments" if batch else "Historical test set • retrospective review")
    + " · Logistic regression for transparent scoring"
)
q["Probability"] = model.predict_proba(enc.transform(q))[:, 1]
q["Risk"] = classify(q.Probability, t)
for c in cats:
    selected = s.multiselect(c, sorted(q[c].unique()))
    if selected:
        q = q[q[c].isin(selected)]
q = q.sort_values("Probability", ascending=False)
overview, action, explain, study = st.tabs(
    ["Overview", "Action queue", "Order detail", "Model study"]
)
if q.empty:
    st.info("No matches. Clear a filter to restore results.")
else:
    with overview:
        for col, label, value in zip(
            st.columns(3),
            ["Records", "High risk", "Mean probability"],
            [
                f"{len(q):,}",
                int((q.Risk == "High").sum()),
                f"{q.Probability.mean():.1%}",
            ],
        ):
            col.metric(label, value, border=True)
        l, r = st.columns(2)
        l.subheader("Risk distribution")
        l.bar_chart(
            q.Risk.value_counts().reindex(["Low", "Medium", "High"], fill_value=0),
            color="#087F76",
        )
        r.subheader("Mean probability by mode")
        r.bar_chart(q.groupby(cats[0]).Probability.mean(), color="#315999")
        st.subheader("Region × shipping mode")
        st.caption("Mean predicted probability • blank cells have no observations")
        st.dataframe(
            q.pivot_table(index=cats[1], columns=cats[0], values="Probability")
            .style.background_gradient(cmap="YlOrRd", axis=None, vmin=0, vmax=1)
            .format("{:.1%}", na_rep=""),
            use_container_width=True,
        )
    with action:
        st.write(
            "Check carrier capacity and dispatch deadlines before contacting customers."
        )
        h = q[q.Risk == "High"][["Probability"] + cats + ["Days", "Units"]]
        st.dataframe(
            h.style.format({"Probability": "{:.1%}"}), use_container_width=True
        )
        # Escape potential spreadsheet formulas in user-supplied text and IDs.
        export = h.reset_index()
        for c in ["Order"] + cats:
            export[c] = export[c].str.replace(r"^([=+@-])", r"'\1", regex=True)
        st.download_button(
            "Export review queue", export.to_csv(index=False), "review.csv"
        )
    with explain:
        key = st.selectbox("Order or row ID", q.index)
        row = q.loc[[key]]
        st.metric("Estimated delay probability", f"{row.Probability.iloc[0]:.1%}")
        st.dataframe(row[cats + nums])
        effects = pd.Series(
            enc.transform(row)[0] * model.coef_[0], index=enc.get_feature_names_out()
        )
        st.caption(
            "Contributions to log odds above or below the intercept. Positive terms increase the score. Associations do not establish cause."
        )
        st.bar_chart(effects[effects != 0].sort_values(), horizontal=True)
with study:
    st.caption("Full test set • sidebar filters apply only to operations views")
    m = evaluate(te[target], scores, t)
    st.dataframe(m)
    st.write(
        "TN and TP count correct classifications. FP counts false alarms and FN counts missed delays. Lower Brier scores indicate smaller probability errors."
    )
    table = (
        a.groupby(cats[0])[target]
        .agg(["size", "mean"])
        .sort_values("mean", ascending=False)
    )
    st.dataframe(table)
    st.caption("Historical record count and observed late fraction by shipping mode")
    tag = "SYNTHETIC EXAMPLE ONLY" if fake else "Draft • unpublished"
    summary = f"""# Dispatch planning | {tag}

Across {len(a):,} historical records, {a[target].mean():.1%} were labeled late.
At a {t:.1%} cutoff, logistic regression flagged {int(m.loc['Logistic','TP']+m.loc['Logistic','FP'])} of {len(te)} test records and missed {int(m.loc['Logistic','FN'])} delays.
Pilot the review queue with dispatch staff. Track missed deadlines, false alarms and intervention costs by region before allocating public resources. Avoid automatic penalties based on predictions.
"""
    paper = f"""# Pre-dispatch late delivery prediction | {tag}

## Research question
Can information available at booking distinguish late from on-time deliveries?

## Data and exploratory analysis
{audit}. The observed late fraction was {a[target].mean():.1%}. The highest observed fraction was in {table.index[0]} ({table.iloc[0]['mean']:.1%}). Small groups may be unstable.

    {table.to_string().replace(chr(10),chr(10)+'    ')}

## Method
We excluded incomplete or conflicting records, one-hot encoded mode, region, market and segment, and standardized scheduled days, units, line count, units per planned day (minimum denominator one) and priority flag. A stratified 80/20 split with seed 42 kept preprocessing in training. We compared logistic regression, a class-balanced random forest and histogram gradient boosting. Actual transit duration and final statuses were excluded.

## Test results at {t:.1%}
    {m.round(4).to_string().replace(chr(10),chr(10)+'    ')}

{m.AUC.idxmax()} achieved the highest observed AUC. Logistic scoring supports additive explanations. AUC measures ranking while Brier measures probability error. Threshold changes alter review workload.

## Discussion
{summary.split(chr(10),2)[2]}
A random split cannot establish future performance. Validate against later shipments, audit cancellations and duplicate lines, assess calibration and check subgroup errors before deployment. Without order IDs, multiple lines may cross splits. No causal or financial benefit was measured.

## Sources
{'Generated demo records' if fake else 'User-supplied history'} and Unified Mentor project brief 28358. Implementation uses scikit-learn (Pedregosa et al., JMLR 12, 2011).
"""
    st.download_button("Research draft", paper, "study.md")
    st.download_button("Executive summary", summary, "summary.md")
