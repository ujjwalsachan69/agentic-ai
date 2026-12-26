"""V22 is historical; run `python main.py check` for the active V24 audit."""
import json


def run():
    return {
        "release": "V22",
        "status": "historical_only",
        "active_architecture_check": "python main.py check",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
