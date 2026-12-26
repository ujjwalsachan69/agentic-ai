import json
import tempfile
import unittest
from pathlib import Path

from g1.foundation_training import apply_output_adapter, train_output_adapter


class FoundationTrainingTests(unittest.TestCase):
    def row(self, model, symbol, timestamp, horizon, value, label_end):
        package = {
            "model": model,
            "symbol": symbol,
            "timestamp": timestamp,
            "horizon_seconds": horizon,
            "decision": "BUY" if value > 0 else "SELL",
            "expected_return": value,
            "expected_volatility": abs(value) + 0.01,
            "confidence": 0.5,
            "uncertainty": 0.1,
            "expected_price_range": {"low": 100.0 + value, "high": 102.0 + value},
            "valid_until": timestamp + horizon * 1000,
        }
        targets = {
            "realized_return": 2.0 * value + 0.02,
            "realized_volatility": 2.0 * (abs(value) + 0.01) + 0.01,
            "realized_low": 99.0 + value,
            "realized_high": 103.0 + value,
        }
        if model == "TickSSM3":
            package.update(predicted_order_flow_imbalance=value, jump_probability=0.2)
            targets.update(realized_order_flow_imbalance=2.0 * value + 0.02,
                           realized_jump=0.3)
        return {"package": package, "targets": targets, "label_end_ms": label_end}

    def test_adapter_trains_and_applies_to_matching_package_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = [self.row("Kronos", "MNQ", t, 60, x, t + 60000)
                     for t, x in zip((0, 100000, 200000, 300000), (0.01, 0.02, 0.03, 0.04))]
            validation = [self.row("Kronos", "MNQ", t, 60, x, t + 60000)
                          for t, x in zip((500000, 600000), (0.05, 0.06))]
            train_path, validation_path = root / "train.jsonl", root / "validation.jsonl"
            train_path.write_text("".join(json.dumps(row) + "\n" for row in train))
            validation_path.write_text("".join(json.dumps(row) + "\n" for row in validation))
            checkpoint = root / "adapter.pt"

            metrics = train_output_adapter(
                "Kronos", "MNQ", 60, train_path, validation_path, checkpoint,
                epochs=300, learning_rate=0.05,
            )
            package = dict(validation[-1]["package"])
            adapted = apply_output_adapter(package, checkpoint)

            self.assertLessEqual(
                metrics["validation_normalized_mse"],
                metrics["baseline_normalized_mse"],
            )
            self.assertNotEqual(adapted["expected_return"], package["expected_return"])
            self.assertLess(adapted["expected_price_range"]["low"],
                            adapted["expected_price_range"]["high"])
            self.assertEqual(adapted["adapter"], "forecast_output_adapter_v1")
            with self.assertRaisesRegex(ValueError, "symbol mismatch"):
                apply_output_adapter(dict(package, symbol="ES"), checkpoint)

    def test_training_rejects_overlapping_train_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path, validation_path = root / "train.jsonl", root / "validation.jsonl"
            train_path.write_text(json.dumps(
                self.row("Kronos", "MNQ", 100000, 60, 0.01, 160000)
            ) + "\n")
            validation_path.write_text(json.dumps(
                self.row("Kronos", "MNQ", 150000, 60, 0.02, 210000)
            ) + "\n")
            with self.assertRaisesRegex(ValueError, "overlap validation"):
                train_output_adapter(
                    "Kronos", "MNQ", 60, train_path, validation_path,
                    root / "adapter.pt",
                )

    def test_tickssm_adapter_is_independent_and_preserves_output_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = [self.row("TickSSM3", "MNQ", t, 60, x, t + 60000)
                     for t, x in zip((0, 100000, 200000), (-0.2, 0.0, 0.2))]
            validation = [self.row("TickSSM3", "MNQ", t, 60, x, t + 60000)
                          for t, x in zip((500000, 600000), (-0.1, 0.1))]
            train_path, validation_path = root / "train.jsonl", root / "validation.jsonl"
            train_path.write_text("".join(json.dumps(row) + "\n" for row in train))
            validation_path.write_text("".join(json.dumps(row) + "\n" for row in validation))
            checkpoint = root / "tickssm-adapter.pt"
            train_output_adapter(
                "TickSSM3", "MNQ", 60, train_path, validation_path,
                checkpoint, epochs=20, learning_rate=0.01,
            )
            package = apply_output_adapter(dict(validation[-1]["package"]), checkpoint)
            self.assertGreaterEqual(package["jump_probability"], 0.0)
            self.assertLessEqual(package["jump_probability"], 1.0)
            self.assertGreaterEqual(package["predicted_order_flow_imbalance"], -1.0)
            self.assertLessEqual(package["predicted_order_flow_imbalance"], 1.0)


if __name__ == "__main__":
    unittest.main()
