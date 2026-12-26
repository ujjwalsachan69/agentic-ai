"""Persistent, output-level adapters trained on realized forecast targets."""

import json
import math
import os
import tempfile
import copy
from pathlib import Path

import torch
from torch import nn

FIELDS = {
    "Kronos": {
        "expected_return": "realized_return",
        "expected_volatility": "realized_volatility",
        "expected_range_center": "range_center",
        "expected_range_width": "range_width",
    },
    "TickSSM3": {
        "expected_return": "realized_return",
        "expected_volatility": "realized_volatility",
        "predicted_order_flow_imbalance": "realized_order_flow_imbalance",
        "jump_probability": "realized_jump",
    },
}


class ForecastOutputAdapter(nn.Module):
    """Small persistent affine adapter over public forecast fields."""

    def __init__(self, fields):
        super().__init__()
        self.fields = tuple(fields)
        self.scale = nn.Parameter(torch.ones(len(self.fields)))
        self.bias = nn.Parameter(torch.zeros(len(self.fields)))

    def forward(self, values):
        adapted = values * self.scale + self.bias
        outputs = []
        for index, field in enumerate(self.fields):
            value = adapted[:, index]
            if field in ("expected_volatility", "jump_probability", "expected_range_width"):
                value = value.clamp_min(0.0)
            if field == "jump_probability":
                value = value.clamp_max(1.0)
            if field == "predicted_order_flow_imbalance":
                value = value.clamp(-1.0, 1.0)
            outputs.append(value)
        return torch.stack(outputs, dim=1)


def _read_rows(path, model, symbol, horizon):
    rows = []
    seen = set()
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            package = row.get("package")
            targets = row.get("targets")
            if not isinstance(package, dict) or not isinstance(targets, dict):
                raise ValueError(f"{path}:{line_number}: expected package and targets objects")
            if (package.get("model") != model or package.get("symbol") != symbol
                    or package.get("horizon_seconds") != horizon):
                raise ValueError(f"{path}:{line_number}: model, symbol, or horizon mismatch")
            timestamp = package.get("timestamp")
            label_end = row.get("label_end_ms")
            if (type(timestamp) is not int or timestamp < 0
                    or type(label_end) is not int):
                raise ValueError(f"{path}:{line_number}: integer timestamp and label_end_ms required")
            if label_end < timestamp + horizon * 1000:
                raise ValueError(f"{path}:{line_number}: target does not cover forecast horizon")
            if timestamp in seen:
                raise ValueError(f"{path}:{line_number}: duplicate timestamp")
            seen.add(timestamp)
            predictions = []
            actuals = []
            for prediction_field, target_field in FIELDS[model].items():
                if prediction_field.startswith("expected_range_"):
                    price_range = package.get("expected_price_range")
                    if not isinstance(price_range, dict):
                        raise ValueError(f"{path}:{line_number}: expected price range required")
                    low = price_range.get("low")
                    high = price_range.get("high")
                    target_low = targets.get("realized_low")
                    target_high = targets.get("realized_high")
                    if any(type(value) not in (int, float)
                           for value in (low, high, target_low, target_high)):
                        raise ValueError(f"{path}:{line_number}: realized range targets required")
                    if high < low or target_high < target_low:
                        raise ValueError(f"{path}:{line_number}: invalid forecast or realized range")
                    if prediction_field == "expected_range_center":
                        prediction, target = (float(low) + float(high)) / 2.0, (
                            float(target_low) + float(target_high)
                        ) / 2.0
                    else:
                        prediction, target = (float(high) - float(low)) / 2.0, (
                            float(target_high) - float(target_low)
                        ) / 2.0
                else:
                    prediction = package.get(prediction_field)
                    target = targets.get(target_field)
                if type(prediction) not in (int, float) or type(target) not in (int, float):
                    raise ValueError(f"{path}:{line_number}: missing numeric {prediction_field}/{target_field}")
                prediction, target = float(prediction), float(target)
                if not math.isfinite(prediction) or not math.isfinite(target):
                    raise ValueError(f"{path}:{line_number}: non-finite forecast target")
                predictions.append(prediction)
                actuals.append(target)
            rows.append((timestamp, label_end, predictions, actuals))
    if not rows:
        raise ValueError(f"{path}: no training records")
    if [row[0] for row in rows] != sorted(row[0] for row in rows):
        raise ValueError(f"{path}: timestamps must be chronological")
    return rows


def train_output_adapter(model, symbol, horizon_seconds, train_path, validation_path,
                         output_path, epochs=10, learning_rate=1e-4,
                         retention_weight=1e-3):
    """Fit one model/symbol/horizon adapter using train and validation only."""
    if model not in FIELDS:
        raise ValueError(f"unsupported foundation model: {model}")
    if not isinstance(symbol, str) or not symbol:
        raise ValueError("symbol is required")
    if type(horizon_seconds) is not int or horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be a positive integer")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(retention_weight) or retention_weight < 0:
        raise ValueError("retention_weight must be nonnegative and finite")

    train = _read_rows(train_path, model, symbol, horizon_seconds)
    validation = _read_rows(validation_path, model, symbol, horizon_seconds)
    if max(row[1] for row in train) >= min(row[0] for row in validation):
        raise ValueError("training labels overlap validation observations")

    x_train = torch.tensor([row[2] for row in train], dtype=torch.float32)
    y_train = torch.tensor([row[3] for row in train], dtype=torch.float32)
    x_val = torch.tensor([row[2] for row in validation], dtype=torch.float32)
    y_val = torch.tensor([row[3] for row in validation], dtype=torch.float32)
    target_scale = y_train.std(dim=0, unbiased=False).clamp_min(1e-6)

    adapter = ForecastOutputAdapter(FIELDS[model]).cpu()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=learning_rate)
    with torch.no_grad():
        baseline_loss = float((((adapter(x_val) - y_val) / target_scale) ** 2).mean())
    best_loss = baseline_loss
    best_state = {key: value.detach().clone() for key, value in adapter.state_dict().items()}
    best_optimizer = copy.deepcopy(optimizer.state_dict())
    for _ in range(epochs):
        adapter.train()
        optimizer.zero_grad()
        prediction = adapter(x_train)
        loss = (((prediction - y_train) / target_scale) ** 2).mean()
        loss = loss + retention_weight * (
            (adapter.scale - 1.0).pow(2).mean() + adapter.bias.pow(2).mean()
        )
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()

        adapter.eval()
        with torch.no_grad():
            val_loss = float((((adapter(x_val) - y_val) / target_scale) ** 2).mean())
        if not math.isfinite(val_loss):
            raise ValueError("non-finite validation loss")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in adapter.state_dict().items()}
            best_optimizer = copy.deepcopy(optimizer.state_dict())

    if best_state is None:
        raise RuntimeError("adapter training produced no validation checkpoint")
    adapter.load_state_dict(best_state)
    checkpoint = {
        "schema": "forecast_output_adapter_v1",
        "model": model,
        "symbol": symbol,
        "horizon_seconds": horizon_seconds,
        "fields": list(adapter.fields),
        "state_dict": adapter.state_dict(),
        "optimizer_state_dict": best_optimizer,
        "train_end_ms": max(row[1] for row in train),
        "validation_start_ms": min(row[0] for row in validation),
        "metrics": {"validation_normalized_mse": best_loss,
                    "baseline_normalized_mse": baseline_loss},
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix=".adapter-")
    try:
        with os.fdopen(fd, "wb") as target:
            torch.save(checkpoint, target)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return checkpoint["metrics"]


def apply_output_adapter(package, checkpoint_path):
    """Apply a matching persistent adapter to a public decision package."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema") != "forecast_output_adapter_v1":
        raise ValueError("unsupported forecast adapter checkpoint schema")
    for key in ("model", "symbol", "horizon_seconds"):
        if package.get(key) != checkpoint.get(key):
            raise ValueError(f"forecast adapter {key} mismatch")
    adapter = ForecastOutputAdapter(checkpoint["fields"])
    adapter.load_state_dict(checkpoint["state_dict"])
    inputs = []
    for field in adapter.fields:
        if field.startswith("expected_range_"):
            price_range = package.get("expected_price_range")
            if not isinstance(price_range, dict):
                raise ValueError("package expected_price_range is required by adapter")
            low, high = float(price_range["low"]), float(price_range["high"])
            inputs.append((low + high) / 2.0 if field.endswith("center")
                          else (high - low) / 2.0)
        else:
            inputs.append(float(package[field]))
    values = torch.tensor([inputs], dtype=torch.float32)
    adapter.eval()
    with torch.no_grad():
        adapted = adapter(values).reshape(-1).tolist()
    result = dict(package)
    range_center = range_width = None
    for field, value in zip(adapter.fields, adapted):
        if field == "expected_range_center":
            range_center = value
            continue
        if field == "expected_range_width":
            range_width = max(0.0, value)
            continue
        if field in ("expected_volatility", "jump_probability"):
            value = max(0.0, value)
        if field == "jump_probability":
            value = min(1.0, value)
        if field == "predicted_order_flow_imbalance":
            value = max(-1.0, min(1.0, value))
        if not math.isfinite(value):
            raise ValueError(f"adapter produced non-finite {field}")
        result[field] = value
    if range_center is not None and range_width is not None:
        if not math.isfinite(range_center) or not math.isfinite(range_width):
            raise ValueError("adapter produced non-finite expected price range")
        result["expected_price_range"] = {
            "low": range_center - range_width,
            "high": range_center + range_width,
        }
    result["decision"] = (
        "BUY" if result["expected_return"] > 0 else
        "SELL" if result["expected_return"] < 0 else "NO_TRADE"
    )
    result["adapter"] = checkpoint["schema"]
    result["adapter_train_end_ms"] = checkpoint["train_end_ms"]
    return result
