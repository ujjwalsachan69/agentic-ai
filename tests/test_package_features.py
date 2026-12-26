import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from g1.package_features import (
    export_package_features,
    package_features,
    validate_package_registry,
)
from main import main as main_cli

ROOT = Path(__file__).resolve().parents[1]


class PackageFeatureTests(unittest.TestCase):
    def setUp(self):
        self.registry = json.loads((ROOT / "config" / "features_v24.json").read_text())
        self.kronos = {
            "model": "Kronos", "symbol": "MNQ", "timestamp": 1000,
            "horizon_seconds": 60, "decision": "BUY", "confidence": 0.8,
            "expected_return": 0.001, "expected_volatility": 0.002,
            "uncertainty": 0.1, "valid_until": 2000,
            "expected_price_range": {"low": 100.0, "high": 102.0},
        }
        self.tickssm = {
            "model": "TickSSM3", "symbol": "MNQ", "timestamp": 1000,
            "horizon_seconds": 60, "decision": "SELL", "confidence": 0.7,
            "expected_return": -0.001, "expected_volatility": 0.003,
            "uncertainty": 0.2, "valid_until": 2000,
            "predicted_order_flow_imbalance": -0.4, "jump_probability": 0.05,
        }

    def test_function_features_only_use_public_packages(self):
        validate_package_registry(self.registry)
        f1 = package_features(1, {"Kronos": self.kronos}, 1000, self.registry)
        f2 = package_features(2, {"TickSSM3": self.tickssm}, 1000, self.registry)
        f3 = package_features(
            3, {"Kronos": self.kronos, "TickSSM3": self.tickssm}, 1000, self.registry
        )
        self.assertEqual(f1["kronos_direction"], 1)
        self.assertEqual(f2["tickssm_predicted_order_flow_imbalance"], -0.4)
        self.assertEqual(f3["tickssm_direction"], -1)
        self.assertFalse(any("LHS" in name or "RHS" in name for name in f3))

    def test_joint_function_input_rejects_misaligned_package_timestamps(self):
        tickssm = dict(self.tickssm, timestamp=1001)
        with self.assertRaisesRegex(ValueError, "must match"):
            package_features(
                3, {"Kronos": self.kronos, "TickSSM3": tickssm}, 1001, self.registry
            )

    def test_only_f6_f7_receive_parallel_lhs5_rhs1_dependencies(self):
        f5 = package_features(
            5, {"Kronos": self.kronos, "TickSSM3": self.tickssm},
            1000, self.registry,
        )
        f6 = package_features(
            6, {"Kronos": self.kronos, "TickSSM3": self.tickssm},
            1000, self.registry,
        )
        self.assertNotIn("lhs5_tickssm_direction", f5)
        self.assertNotIn("rhs1_kronos_direction", f5)
        self.assertEqual(f6["lhs5_tickssm_direction"], -1)
        self.assertEqual(f6["rhs1_kronos_direction"], 1)
        self.assertEqual(f6["lhs5_tickssm_order_flow_imbalance"], -0.4)
        self.assertEqual(f6["rhs1_kronos_expected_low"], 100.0)

    def test_export_uses_only_aligned_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kronos_path = root / "kronos.jsonl"
            tickssm_path = root / "tickssm.jsonl"
            kronos_path.write_text(json.dumps(self.kronos) + "\n")
            tickssm_path.write_text(json.dumps(self.tickssm) + "\n")
            output = root / "F3.jsonl"
            count = export_package_features(
                3, ROOT / "config" / "features_v24.json", output,
                kronos_path=kronos_path, tickssm_path=tickssm_path,
            )
            row = json.loads(output.read_text().strip())
            self.assertEqual(count, 1)
            self.assertEqual(row["trigger"], "foundation_package")
            self.assertEqual(row["features"]["kronos_expected_low"], 100.0)

    def test_export_rejects_unmatched_streams_without_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kronos_path = root / "kronos.jsonl"
            tickssm_path = root / "tickssm.jsonl"
            tickssm = dict(self.tickssm, timestamp=1001)
            kronos_path.write_text(json.dumps(self.kronos) + "\n")
            tickssm_path.write_text(json.dumps(tickssm) + "\n")
            output = root / "F3.jsonl"
            with self.assertRaisesRegex(ValueError, "not fully aligned"):
                export_package_features(
                    3, ROOT / "config" / "features_v24.json", output,
                    kronos_path=kronos_path, tickssm_path=tickssm_path,
                )
            self.assertFalse(output.exists())

    def test_export_cli_uses_package_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kronos_path = root / "kronos.jsonl"
            tickssm_path = root / "tickssm.jsonl"
            kronos_path.write_text(json.dumps(self.kronos) + "\n")
            tickssm_path.write_text(json.dumps(self.tickssm) + "\n")
            output = root / "F3.jsonl"
            stdout = StringIO()
            with redirect_stdout(stdout):
                main_cli([
                    "export-features", "--function", "3",
                    "--kronos-packages", str(kronos_path),
                    "--tickssm-packages", str(tickssm_path),
                    "--output", str(output),
                ])
            self.assertIn('"rows": 1', stdout.getvalue())
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
