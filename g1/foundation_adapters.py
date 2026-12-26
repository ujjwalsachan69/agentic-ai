"""Independent Kronos and TickSSM 3 adapter boundaries."""

import json
import math
from pathlib import Path

import numpy as np


class FoundationAdapter:
    model_name = "Foundation"

    def __init__(self, checkpoint=None, symbol=None, horizon_seconds=60):
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.symbol = symbol
        self.horizon_seconds = int(horizon_seconds)
        self.model = None
        self.metadata = {}
        self.loaded = False
        self._load()

    def _load(self):
        if not self.checkpoint:
            return
        path = Path(self.checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        suffix = path.suffix.lower()
        try:
            if suffix in (".pt", ".pth", ".jit", ".ts"):
                import torch
                self.model = torch.jit.load(str(path), map_location="cpu")
                self.model.eval()
            elif suffix == ".json":
                self.metadata = json.loads(path.read_text())
                checkpoint = self.metadata.get("torchscript_checkpoint")
                if checkpoint:
                    import torch
                    resolved = Path(checkpoint)
                    if not resolved.is_absolute():
                        resolved = path.parent / resolved
                    self.model = torch.jit.load(str(resolved), map_location="cpu")
                    self.model.eval()
            else:
                raise ValueError(f"unsupported checkpoint format: {suffix}")
        except Exception as exc:
            raise RuntimeError(f"failed to load {self.model_name} checkpoint: {exc}") from exc
        self.loaded = self.model is not None or bool(self.metadata)

    def require_loaded(self):
        if not self.loaded:
            raise RuntimeError(
                f"{self.model_name} checkpoint is not configured. "
                "Set an independent local TorchScript or JSON checkpoint."
            )

    def _numeric_output(self, output):
        import torch
        if isinstance(output, dict):
            return output
        if torch.is_tensor(output):
            values = output.detach().cpu().reshape(-1).tolist()
        elif isinstance(output, (list, tuple, np.ndarray)):
            values = np.asarray(output, dtype=np.float64).reshape(-1).tolist()
        else:
            raise ValueError("model output must be a tensor or object")
        if len(values) < 3:
            raise ValueError("model output must contain [expected_return, expected_volatility, confidence]")
        return {
            "expected_return": float(values[0]),
            "expected_volatility": float(values[1]),
            "confidence": float(values[2]),
        }

    def _finite(self, values):
        for key, value in values.items():
            if isinstance(value, (int, float, np.floating)):
                if not math.isfinite(float(value)):
                    raise ValueError(f"model produced non-finite {key}")

    def _apply_persistent_adapter(self, package):
        adapter_path = self.metadata.get("adapter_checkpoint")
        if not adapter_path:
            return package
        path = Path(adapter_path)
        if not path.is_absolute():
            path = Path(self.checkpoint).resolve().parent / path
        if not path.is_file():
            raise FileNotFoundError(f"forecast adapter checkpoint not found: {path}")
        from .foundation_training import apply_output_adapter
        return apply_output_adapter(package, path)

    def restore_latest_checkpoint(self, checkpoint_path):
        """Bind an explicitly selected, versioned instrument adapter checkpoint."""
        from pathlib import Path
        path=Path(checkpoint_path)
        if not path.is_file(): raise FileNotFoundError(f'foundation adapter checkpoint missing: {path}')
        import torch
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        if checkpoint.get('schema')!='forecast_output_adapter_v1':
            raise ValueError('unsupported forecast adapter checkpoint schema')
        if checkpoint.get('model')!=self.model_name or checkpoint.get('symbol')!=self.symbol or checkpoint.get('horizon_seconds')!=self.horizon_seconds:
            raise ValueError('foundation adapter checkpoint identity mismatch')
        self.adapter_checkpoint=str(path)
        return checkpoint


class KronosAdapter(FoundationAdapter):
    model_name = "Kronos"

    def _load(self):
        if not self.checkpoint:
            return
        path = Path(self.checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Kronos checkpoint not found: {path}")
        if path.suffix.lower() == ".json":
            self.metadata = json.loads(path.read_text())
            source = Path(__file__).resolve().parents[1] / "external" / "Kronos"
            import sys
            sys.path.insert(0, str(source))
            from model import Kronos, KronosPredictor, KronosTokenizer
            import torch
            tokenizer_id = self.metadata.get("tokenizer_id", "NeoQuasar/Kronos-Tokenizer-base")
            model_id = self.metadata.get("model_id", "NeoQuasar/Kronos-small")
            tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
            model = Kronos.from_pretrained(model_id)
            device = self.metadata.get("device")
            if device is None:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self.predictor = KronosPredictor(model, tokenizer, device=device,
                                             max_context=int(self.metadata.get("max_context", 512)))
            self.loaded = True
            return
        super()._load()

    def predict(self, ohlcv_window, timestamp_ms, valid_until_ms=None):
        self.require_loaded()
        if self.horizon_seconds not in (60, 180, 300):
            raise ValueError("Kronos horizon_seconds must be 60, 180, or 300")
        if not isinstance(ohlcv_window, list) or len(ohlcv_window) != 256:
            raise ValueError("Kronos requires exactly 256 OHLCV bars")
        previous_timestamp = None
        for index, bar in enumerate(ohlcv_window):
            timestamp = bar.get("timestamp_ms")
            if type(timestamp) is not int or timestamp < 0:
                raise ValueError(f"Kronos bar {index} requires integer timestamp_ms")
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                raise ValueError("Kronos bar timestamps must strictly increase")
            previous_timestamp = timestamp
        if getattr(self, "predictor", None) is not None:
            import pandas as pd
            rows = []
            timestamps = []
            for bar in ohlcv_window:
                rows.append({
                    "open": float(bar["open"]), "high": float(bar["high"]),
                    "low": float(bar["low"]), "close": float(bar["close"]),
                    "volume": float(bar.get("volume", 0.0)),
                    "amount": float(bar.get(
                        "amount",
                        float(bar.get("volume", 0.0))
                        * (float(bar["open"]) + float(bar["high"])
                           + float(bar["low"]) + float(bar["close"])) / 4.0,
                    )),
                })
                timestamps.append(pd.Timestamp(bar["timestamp_ms"], unit="ms", tz="UTC"))
            df = pd.DataFrame(rows)
            x_timestamp = pd.Series(timestamps)
            pred_len = 5
            pred_times = pd.date_range(start=x_timestamp.iloc[-1] + pd.Timedelta(minutes=1), periods=pred_len, freq="1min")
            forecast = self.predictor.predict(df=df, x_timestamp=x_timestamp,
                                              y_timestamp=pd.Series(pred_times), pred_len=pred_len,
                                              T=float(self.metadata.get("temperature", 1.0)),
                                              top_p=float(self.metadata.get("top_p", 0.9)),
                                              sample_count=int(self.metadata.get("sample_count", 1)),
                                              verbose=False)
            horizon_bars = self.horizon_seconds // 60
            if len(forecast) < horizon_bars:
                raise ValueError("Kronos returned fewer forecast bars than the requested horizon")
            last_close = float(df["close"].iloc[-1])
            horizon_forecast = forecast.iloc[:horizon_bars]
            final_close = float(horizon_forecast["close"].iloc[-1])
            expected_return = (final_close - last_close) / last_close
            low = float(horizon_forecast[["low", "close", "open", "high"]].min().min())
            high = float(horizon_forecast[["low", "close", "open", "high"]].max().max())
            confidence = float(self.metadata.get("confidence", 0.5))
            volatility = float(horizon_forecast["close"].pct_change().fillna(0.0).std(ddof=0))
            uncertainty = float(horizon_forecast["close"].std(ddof=0)) / max(abs(last_close), 1e-12)
            decision = "BUY" if expected_return > 0 else "SELL" if expected_return < 0 else "NO_TRADE"
            package = {
                "model": "Kronos", "symbol": self.symbol, "timestamp": int(timestamp_ms),
                "horizon_seconds": self.horizon_seconds, "decision": decision,
                "confidence": confidence, "expected_return": expected_return,
                "expected_volatility": volatility, "uncertainty": uncertainty,
                "valid_until": int(valid_until_ms if valid_until_ms is not None else timestamp_ms + self.horizon_seconds * 1000),
                "expected_price_range": {"low": low, "high": high},
            }
            return self._apply_persistent_adapter(package)
        import torch
        rows = []
        for bar in ohlcv_window:
            rows.append([bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]])
        tensor = torch.tensor([rows], dtype=torch.float32)
        with torch.no_grad():
            raw = self.model(tensor)
        values = self._numeric_output(raw)
        self._finite(values)
        confidence = max(0.0, min(1.0, float(values["confidence"])))
        expected_return = float(values["expected_return"])
        decision = "BUY" if expected_return > 0 else "SELL" if expected_return < 0 else "NO_TRADE"
        package = {
            "model": "Kronos", "symbol": self.symbol, "timestamp": int(timestamp_ms),
            "horizon_seconds": self.horizon_seconds, "decision": decision,
            "confidence": confidence, "expected_return": expected_return,
            "expected_volatility": max(0.0, float(values["expected_volatility"])),
            "uncertainty": max(0.0, float(values.get("uncertainty", 0.0))),
            "valid_until": int(valid_until_ms if valid_until_ms is not None else timestamp_ms + self.horizon_seconds * 1000),
        }
        if "low" in values and "high" in values:
            package["expected_price_range"] = {"low": float(values["low"]), "high": float(values["high"])}
        return self._apply_persistent_adapter(package)


class TickSSMAdapter(FoundationAdapter):
    model_name = "TickSSM3"

    def _load(self):
        if not self.checkpoint:
            return
        path = Path(self.checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"TickSSM3 checkpoint not found: {path}")
        if path.suffix.lower() == ".json":
            self.metadata = json.loads(path.read_text())
            checkpoint_id = self.metadata.get("hf_repo", "koderAP/TickSSM-3-3.5M")
            filename = self.metadata.get("filename", "tickssm_v3_3.5m.pt")
            import torch
            from huggingface_hub import hf_hub_download
            from tickssm import FlowSSM, FlowSSMConfig, OnlineRunSession
            ckpt_path = hf_hub_download(repo_id=checkpoint_id, filename=filename)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = FlowSSM(FlowSSMConfig.from_dict(ckpt["config"]))
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            device = self.metadata.get("device")
            if device is None:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model = model.to(device)
            self.session = OnlineRunSession(model, tau_sec=float(self.metadata.get("tau_sec", 120.0)), device=torch.device(device))
            self._last_event_us = -1
            self.loaded = True
            return
        super()._load()

    def predict(self, tick_window, timestamp_ms, valid_until_ms=None):
        self.require_loaded()
        if not isinstance(tick_window, list) or not tick_window:
            raise ValueError("TickSSM3 requires a non-empty tick window")
        if getattr(self, "session", None) is not None:
            import torch
            import numpy as np
            device = self.session.device
            horizons = tuple(float(h) for h in self.session.horizons_sec)
            if self.horizon_seconds not in horizons:
                raise ValueError(f"TickSSM3 horizon must be one of {horizons}")
            horizon_index = horizons.index(float(self.horizon_seconds))
            validated_events = []
            previous_event_us = self._last_event_us
            for event in tick_window:
                event_us = event.get("timestamp_us")
                if type(event_us) is not int or event_us <= previous_event_us:
                    raise ValueError("TickSSM3 events must have strictly increasing timestamps")
                if event_us > int(timestamp_ms) * 1000:
                    raise ValueError("TickSSM3 event is later than the decision timestamp")
                x_values = np.asarray(event.get("x"), dtype=np.float32)
                if x_values.shape != (int(self.session.model.config.in_features),):
                    raise ValueError("TickSSM3 event x has the wrong feature dimension")
                log_dt_value = float(event["log_dt"])
                ret_bps_value = float(event["ret_bps"])
                side_value = float(event["side"])
                if not all(np.isfinite(value) for value in (log_dt_value, ret_bps_value, side_value)):
                    raise ValueError("TickSSM3 event contains non-finite values")
                if not -1.0 <= side_value <= 1.0:
                    raise ValueError("TickSSM3 event side must be in [-1, 1]")
                validated_events.append((event_us, x_values, log_dt_value, ret_bps_value, side_value))
                previous_event_us = event_us
            for event_us, x_values, log_dt_value, ret_bps_value, side_value in validated_events:
                x = torch.tensor([x_values], dtype=torch.float32, device=device)
                log_dt = torch.tensor([log_dt_value], dtype=torch.float32, device=device)
                out = self.session.step(
                    x, log_dt,
                    timestamp_us=event_us,
                    ret_bps=ret_bps_value,
                    side=side_value,
                )
                self._last_event_us = event_us
            horizon = horizon_index
            ret_bps = float(np.asarray(out["ret_bps"]).reshape(-1)[horizon])
            rv_bps = float(np.asarray(out["rv_bps"]).reshape(-1)[horizon])
            jump_probability = float(np.asarray(out["jump_prob"]).reshape(-1)[horizon])
            ofi = float(np.asarray(out["ofi"]).reshape(-1)[horizon])
            expected_return = ret_bps / 10000.0
            confidence = float(self.metadata.get("confidence", 0.5))
            expected_volatility = rv_bps / 10000.0
            uncertainty = max(0.0, 1.0 - confidence)
            decision = "BUY" if expected_return > 0 else "SELL" if expected_return < 0 else "NO_TRADE"
            package = {
                "model": "TickSSM3", "symbol": self.symbol, "timestamp": int(timestamp_ms),
                "horizon_seconds": self.horizon_seconds, "decision": decision,
                "confidence": confidence, "expected_return": expected_return,
                "expected_volatility": expected_volatility, "uncertainty": uncertainty,
                "valid_until": int(valid_until_ms if valid_until_ms is not None else timestamp_ms + self.horizon_seconds * 1000),
                "predicted_order_flow_imbalance": ofi,
                "jump_probability": jump_probability,
            }
            return self._apply_persistent_adapter(package)
        import torch
        tensor = torch.tensor([tick_window], dtype=torch.float32)
        with torch.no_grad():
            raw = self.model(tensor)
        values = self._numeric_output(raw)
        self._finite(values)
        confidence = max(0.0, min(1.0, float(values["confidence"])))
        expected_return = float(values["expected_return"])
        decision = "BUY" if expected_return > 0 else "SELL" if expected_return < 0 else "NO_TRADE"
        package = {
            "model": "TickSSM3", "symbol": self.symbol, "timestamp": int(timestamp_ms),
            "horizon_seconds": self.horizon_seconds, "decision": decision,
            "confidence": confidence, "expected_return": expected_return,
            "expected_volatility": max(0.0, float(values["expected_volatility"])),
            "uncertainty": max(0.0, float(values.get("uncertainty", 0.0))),
            "valid_until": int(valid_until_ms if valid_until_ms is not None else timestamp_ms + self.horizon_seconds * 1000),
        }
        for field in ("predicted_order_flow_imbalance", "jump_probability"):
            if field in values:
                package[field] = float(values[field])
        return self._apply_persistent_adapter(package)
