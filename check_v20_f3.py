"""V20 F3 additive specification, registry and source-integrity audit."""
import hashlib
import json
from pathlib import Path
from g1.f3_intelligence_v20 import audit_f3_v20

ROOT = Path(__file__).resolve().parent


def verify_manifest():
    manifest = json.loads((ROOT / "config" / "v20_sha256.json").read_text())
    results = {}
    for relative, expected in manifest.items():
        path = ROOT / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        results[relative] = actual == expected
    if not all(results.values()):
        failed = [name for name, valid in results.items() if not valid]
        raise ValueError(f"V20 source-integrity mismatch: {failed}")
    return {"v20_source_integrity": True, "v20_files_checked": len(results)}


if __name__ == "__main__":
    result = verify_manifest()
    result.update(audit_f3_v20())
    print(json.dumps(result, indent=2))
