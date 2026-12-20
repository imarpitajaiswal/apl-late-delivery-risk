# APL Logistics | Late delivery risk prediction

Which shipments should a dispatcher review first? This Streamlit app compares three classifiers using information available before dispatch. A ranked queue and order-level explanations help planners decide where to check carrier capacity or delivery commitments.

> **Demo data** — The included example is fully synthetic. The original APL Logistics dataset is excluded. All demo metrics describe simulated orders only.

## Try the dashboard

1. Start with **Synthetic demo**. The app generates 1,200 orders and scores 240 held-out orders.
2. Filter by shipping mode, region, market or customer segment. Compare the mean risk for each route in **Overview**.
3. Raise the high-risk cutoff from 65% to 80%. Watch how the **Action queue** shrinks, then check missed delays in **Model study**.
4. Choose a record in **Order detail**. Positive contributions increase log odds and negative ones decrease them. These are model associations, not evidence that changing a shipping mode will prevent delays.

## Local setup

Use Python 3.12 in a fresh virtual environment.

    python -m pip install -r requirements.txt
    python -m unittest test_risk
    python test_app.py
    python -m streamlit run app.py

## Input files

Select Upload history to train in memory. Use a trusted private environment for real data. Upload only the columns below. Keep CSV files out of GitHub.

Required CSV headers (UTF-8 or Latin-1)

    Order Id,Shipping Mode,Order Region,Market,Customer Segment,Days for shipment (scheduled),Order Item Quantity,Late_delivery_risk

Use 0 for on time and 1 for late. Omit the outcome for upcoming orders. Order Id is strongly recommended. Without it each row counts separately. Keep one line per item and deduplicate using a source line identifier first. All lines must agree on schedule, categories and historical outcome within each ID. Invalid groups are excluded. Days must be 0–365 and quantities whole numbers from 1 to 1,000,000. Check cancellation coding and data availability at booking. IDs should be pseudonymous. Only open exports from trusted inputs in spreadsheet programs.

## Model study and limitations

The pipeline aggregates by order, then makes an 80/20 stratified split with seed 42. The encoder and scaler learn only from training rows. Inputs include scheduled days, total units, line count, units per planned day (using one day for same-day service), a priority-mode flag, and four categorical fields. Actual transit duration, delivery status and profit are excluded.

| Model | Purpose |
| --- | --- |
| Logistic regression | Score orders and explain individual predictions |
| Random forest | Compare a class-balanced ensemble |
| Histogram gradient boosting | Check for nonlinear patterns |

The study reports ROC-AUC, Brier score, precision, recall, F1 and confusion counts. It also exports a research draft and an executive summary in Markdown. Review them against the source data before use.

The model study uses the entire holdout. Operations filters affect the queue and charts. High starts at the selected cutoff and medium at half that cutoff. These are illustrative policies. Set a cutoff using intervention costs and separate validation data before final testing. Logistic regression is fixed for interpretability. Regional categories are proxies and capture no live traffic. Predictions are uncalibrated. Test on a later period before operational use.

## Streamlit Community Cloud

Choose this repository, branch `main`, entry point `app.py` and Python 3.12. Verify the synthetic demo while signed out. Uploaded data goes to the server running the app. Use a private local instance for sensitive shipments.
