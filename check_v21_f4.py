"""V21 F4 source, registry and functional-intelligence audit."""
import ast, hashlib, json
from pathlib import Path
from g1.f4_intelligence_v21 import audit_f4_v21
ROOT=Path(__file__).resolve().parent
def run():
 m=json.loads((ROOT/"config/v21_sha256.json").read_text()); bad=[]
 for rel,digest in m.items():
  p=ROOT/rel
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest: bad.append(rel)
 if bad: raise ValueError(f"V21 source integrity mismatch: {bad}")
 parsed=[]
 for p in ROOT.rglob("*.py"):
  if "__pycache__" in p.parts: continue
  ast.parse(p.read_text(),filename=str(p.relative_to(ROOT))); parsed.append(str(p.relative_to(ROOT)))
 return {"source_integrity":True,"files_hashed":len(m),"python_files_parsed":len(parsed),**audit_f4_v21()}
if __name__=="__main__": print(json.dumps(run(),indent=2))
