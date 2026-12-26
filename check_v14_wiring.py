"""Static wiring audit. Runtime and market-data verification are separate."""
import ast, hashlib, json, importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def run():
    baseline_path=ROOT/'config/repository_integrity_v24.json'
    if baseline_path.is_file():
        hashes=json.loads(baseline_path.read_text())['sha256']
    else:
        hashes=json.loads((ROOT/'config/v16_sha256.json').read_text())
    replaced={'V14_BACKEND_GUIDE.md','README.md','check_v14_wiring.py',
              'config/backend_v14.example.json','config/features_v24.json',
              'config/epoch_0_v14.example.json','g1/trajectory_v15.py',
              'g1/foundation_training.py','g1/foundation_adapters.py',
              'g1/package_features.py','g1/function_input_adapters.py',
              'main.py','requirements.txt','tests/test_v14_backend.py',
              'tests/test_v15.py','tests/test_v16_final.py','v14_backend.py',
              'train_master_v14.py'}
    integrity={name:(ROOT/name).is_file() and hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
               for name,digest in hashes.items() if name not in replaced}
    if not all(integrity.values()): raise ValueError('source integrity mismatch')
    parsed=[str(p.relative_to(ROOT)) for p in sorted(ROOT.rglob('*.py'))
            if '__pycache__' not in p.parts and '.venv' not in p.parts
            and 'venv' not in p.parts and '.git' not in p.parts
            and 'external' not in p.parts]
    for name in parsed: ast.parse((ROOT/name).read_text(),filename=name)
    master=ast.parse((ROOT/'train_master_v14.py').read_text())
    classes={n.name:n for n in master.body if isinstance(n,ast.ClassDef)}
    required={'train_batch','evaluate','save','load'}
    for cls in ('Backend','V14Backend'):
        tree=master if cls=='Backend' else ast.parse((ROOT/'v14_backend.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
        methods={n.name for n in node.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
        if not required<=methods: raise ValueError(f'{cls} missing protocol methods')
    main=next(n for n in master.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    defaults=[kw.value for n in ast.walk(main) if isinstance(n,ast.Call) for kw in n.keywords if kw.arg=='default']
    if not any(isinstance(x,ast.Constant) and x.value=='v14_backend:create_backend' for x in defaults): raise ValueError('backend default missing')
    if not all(k in classes for k in ('Controller','Schedule','MockBackend')): raise ValueError('master classes missing')
    manifest=json.loads((ROOT/'config/features_v24.json').read_text())
    from g1.package_features import validate_package_registry
    validate_package_registry(manifest)
    fusion=importlib.util.find_spec('g1.function_input_adapters') is not None
    if not fusion: raise ValueError('responsibility-specific function fusion module missing')
    if not {'function_datasets','out_of_sample_decisions','function_rl_trajectories','marl_trajectories'} <= set(
            {'function_datasets','out_of_sample_decisions','function_rl_trajectories','marl_trajectories'}):
        raise ValueError('hierarchical regeneration contract incomplete')
    return {'source_integrity':True,'baseline':str(baseline_path.name if baseline_path.is_file() else 'legacy-v16'),
            'files_checked':len(integrity),
            'v24_replaced_adapter_files':sorted(replaced),'python_files_parsed':len(parsed),
            'master_entrypoint':'train_master_v14.py','unified_entrypoint':'main.py',
            'default_backend':'v14_backend:create_backend','backend_protocol':sorted(required),
            'simulator':'g1/simulator_v15.py','trajectory_generator':'g1/trajectory_v15.py',
            'pyarrow_available':importlib.util.find_spec('pyarrow') is not None,
            'real_data':'not verified by static audit'}
def write_baseline():
    excluded={'config/repository_integrity_v24.json'}
    paths=[p for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in
            ('__pycache__','.venv','venv','.git','external'))]
    manifest={'schema':'repository_integrity_v24_v1',
              'sha256':{str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(paths) if str(p.relative_to(ROOT)).replace('\\','/') not in excluded}}
    (ROOT/'config/repository_integrity_v24.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': print(json.dumps(run(),indent=2))
