import tempfile
import unittest

from g1.foundation_adapters import KronosAdapter, TickSSMAdapter
from g1.v23_correction import calibration_status, record_correction
from g1.v23_dual_intelligence import route_packages, validate_package


class V23DualIntelligenceTests(unittest.TestCase):
    def package(self, model="Kronos", decision="BUY", confidence=0.8):
        return {
            "model": model,
            "symbol": "MNQ",
            "timestamp": 1000,
            "horizon_seconds": 60,
            "decision": decision,
            "confidence": confidence,
            "expected_return": 0.001,
            "expected_volatility": 0.0008,
            "uncertainty": 0.0002,
            "valid_until": 2000,
        }

    def test_package_validation_rejects_expired_package(self):
        with self.assertRaises(ValueError):
            validate_package(self.package(), now_ms=3000, allowed_symbols={"MNQ"})

    def test_package_validation_rejects_invalid_optional_jump_risk(self):
        package = dict(self.package(), jump_probability=1.2)
        with self.assertRaisesRegex(ValueError, "jump_probability"):
            validate_package(package, now_ms=1000, allowed_symbols={"MNQ"})

    def test_route_preserves_independent_packages_for_lower_layers(self):
        tick = self.package("TickSSM3", "BUY", 0.7)
        result = route_packages(
            {"Kronos": self.package(), "TickSSM3": tick},
            now_ms=1000, allowed_symbols={"MNQ"},
        )
        self.assertEqual(set(result["packages"]), {"Kronos", "TickSSM3"})
        self.assertNotIn("decision", result)

    def test_route_rejects_missing_model_package(self):
        tick = self.package("TickSSM3", "SELL", 0.99)
        with self.assertRaisesRegex(ValueError, "both Kronos and TickSSM3"):
            route_packages({"TickSSM3": tick}, now_ms=1000, allowed_symbols={"MNQ"})

    def test_adapters_require_real_checkpoints(self):
        for adapter in (KronosAdapter(symbol="MNQ"), TickSSMAdapter(symbol="MNQ")):
            with self.assertRaises(RuntimeError):
                adapter.require_loaded()

    def test_native_kronos_adapter_loads(self):
        adapter = KronosAdapter(checkpoint="config/kronos.example.json", symbol="MNQ")
        self.assertTrue(adapter.loaded)

    def test_native_tickssm_adapter_loads(self):
        adapter = TickSSMAdapter(checkpoint="config/tickssm.example.json", symbol="MNQ")
        self.assertTrue(adapter.loaded)

    def test_correction_is_persisted_independently(self):
        with tempfile.TemporaryDirectory() as root:
            package = self.package()
            record_correction(root, "MNQ", "Kronos", 1000, 1, package, 5000)
            status = calibration_status(root, "Kronos")
            self.assertEqual(status["count"], 1)
            self.assertEqual(status["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
