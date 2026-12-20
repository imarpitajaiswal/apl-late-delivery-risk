"""Run with python -m unittest test_risk."""

import unittest
import numpy as np
import pandas as pd
from risk import prepare, classify, target, evaluate


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame(
            {
                "Order Id": ["001", "001", "002", "003"],
                "Shipping Mode": "Same Day",
                "Order Region": "East",
                "Market": "Demo",
                "Customer Segment": "Consumer",
                "Days for shipment (scheduled)": 0,
                "Order Item Quantity": [2, 3, 1, 4],
                target: [0, 0, 1, 0],
                "Days for shipping (real)": [0, 0, 4, 0],
                "Delivery Status": ["On time", "On time", "Late", "On time"],
            }
        )

    def test_grouped_features(self):
        orders, _ = prepare(self.raw)
        self.assertEqual(len(orders), 3)
        self.assertEqual(orders.at["001", "Units per day"], 5)
        self.assertEqual(orders.at["001", "Lines"], 2)
        self.assertNotIn("Delivery Status", orders)
        self.assertNotIn("Days for shipping (real)", orders)

    def test_partial_or_conflicting_orders_are_excluded(self):
        for field, value in [("Order Item Quantity", 0), (target, 1), ("Market", None)]:
            raw = self.raw.copy()
            raw.loc[0, field] = value
            orders, _ = prepare(raw)
            self.assertEqual(orders.index.tolist(), ["002", "003"])

    def test_unlabeled_rows(self):
        orders, msg = prepare(
            self.raw.drop(columns=["Order Id", target]), labeled=False
        )
        self.assertNotIn(target, orders)
        self.assertIn("row-level", msg)
        self.assertEqual(len(orders), 4)

    def test_threshold_inclusion(self):
        scores = np.array([0.1, 0.3, 0.6, 0.9])
        self.assertEqual(
            classify(scores, 0.6).tolist(), ["Low", "Medium", "High", "High"]
        )
        m = evaluate([0, 1, 0, 1], {"example": scores}, 0.6)
        self.assertEqual(
            m.loc["example", ["TN", "FP", "FN", "TP"]].tolist(), [1, 1, 1, 1]
        )


if __name__ == "__main__":
    unittest.main()
