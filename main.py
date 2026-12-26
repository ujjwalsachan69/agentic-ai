"""Generation 1 ingestion, dataset, trajectory and training command router."""
import argparse
import json
from pathlib import Path
from g1.io import run, poll, import_ledger
from g1.package_features import export_package_features
from g1.training import observation, outcome, split_labeled, write_predictions

ROOT = Path(__file__).resolve().parent

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='workspace')
    p.add_argument('--config', default=str(ROOT/'config/pipeline.json'))
    s = p.add_subparsers(dest='cmd', required=True)
    for name in ('backfill', 'live'):
        q=s.add_parser(name,help='Legacy LHS/RHS ingestion; not used by V24 training')
        q.add_argument('--lhs',required=True); q.add_argument('--rhs',required=True)
        if name=='live': q.add_argument('--poll-seconds',type=float,default=1)
    q=s.add_parser('export-features',help='Export function features from aligned Kronos/TickSSM packages')
    q.add_argument('--function',type=int,required=True,choices=range(1,8))
    q.add_argument('--registry',default=str(ROOT/'config/features_v24.json'))
    q.add_argument('--kronos-packages')
    q.add_argument('--tickssm-packages')
    q.add_argument('--output',required=True)
    q.add_argument('--provenance',help='JSON object with upstream checkpoint and cycle versions')
    q=s.add_parser('import-ledger'); q.add_argument('--decisions'); q.add_argument('--trades')
    q=s.add_parser('export-rl'); q.add_argument('--trade',required=True); q.add_argument('--asof',type=int,required=True); q.add_argument('--functions',type=int,nargs='+',required=True); q.add_argument('--output',required=True)
    q=s.add_parser('split-dataset'); q.add_argument('--features',required=True); q.add_argument('--labels',required=True); q.add_argument('--output',required=True); q.add_argument('--embargo-ms',type=int,required=True)
    q=s.add_parser('record-predictions'); q.add_argument('--function',type=int,required=True,choices=range(1,8)); q.add_argument('--predictions',required=True); q.add_argument('--model-version',required=True); q.add_argument('--contexts')
    q=s.add_parser('trade-outcome'); q.add_argument('--trade',required=True); q.add_argument('--asof',type=int,required=True)
    q=s.add_parser('legacy-f4-assess',help='Archived V22 assessment using LHS/RHS dependencies')
    q.add_argument('--snapshot',required=True); q.add_argument('--output',required=True)
    q=s.add_parser('legacy-f5-assess',help='Archived V22 assessment using LHS/RHS dependencies')
    q.add_argument('--snapshot',required=True); q.add_argument('--output',required=True)
    q=s.add_parser('v23-route-packages'); q.add_argument('--config',required=True); q.add_argument('--packages',required=True); q.add_argument('--output',required=True); q.add_argument('--now-ms',required=True,type=int)
    q=s.add_parser('v23-correction'); q.add_argument('--root',required=True); q.add_argument('--symbol',required=True); q.add_argument('--model',required=True,choices=('Kronos','TickSSM3')); q.add_argument('--timestamp-ms',required=True,type=int); q.add_argument('--observed-direction',required=True,type=int,choices=(-1,0,1)); q.add_argument('--package',required=True); q.add_argument('--correction-ms',type=int)
    q=s.add_parser('v23-status'); q.add_argument('--root',required=True); q.add_argument('--model',required=True,choices=('Kronos','TickSSM3'))
    q=s.add_parser('v23-predict'); q.add_argument('--model',required=True,choices=('Kronos','TickSSM3')); q.add_argument('--config',required=True); q.add_argument('--input',required=True); q.add_argument('--symbol',required=True); q.add_argument('--timestamp-ms',required=True,type=int); q.add_argument('--horizon-seconds',type=int,default=60); q.add_argument('--output',required=True)
    q=s.add_parser('train-foundation-adapter',help='Fit a persistent output adapter on realized forecast targets')
    q.add_argument('--model',required=True,choices=('Kronos','TickSSM3'))
    q.add_argument('--symbol',required=True); q.add_argument('--horizon-seconds',required=True,type=int)
    q.add_argument('--train',required=True); q.add_argument('--validation',required=True); q.add_argument('--output',required=True)
    q.add_argument('--epochs',type=int,default=10); q.add_argument('--learning-rate',type=float,default=0.0001)
    q=s.add_parser('trajectories'); q.add_argument('--config',dest='trajectory_config',required=True); q.add_argument('--output',required=True); q.add_argument('--backend-base'); q.add_argument('--backend-output')
    q=s.add_parser('train'); q.add_argument('--config',dest='backend_config',required=True); q.add_argument('--schedule'); q.add_argument('--output',required=True); q.add_argument('--resume'); q.add_argument('--backend',default='v14_backend:create_backend'); q.add_argument('--epoch-0-manifest'); q.add_argument('--epoch-0-epochs',type=int,default=10); q.add_argument('--epoch-0-learning-rate',type=float,default=1e-4)
    s.add_parser('check')
    a=p.parse_args(argv)
    if a.cmd in ('backfill','live'):
        with open(a.config) as f: c=json.load(f)
    if a.cmd=='backfill': print('processed:',run(a.root,c,a.lhs,a.rhs))
    elif a.cmd=='live': poll(a.root,c,a.lhs,a.rhs,a.poll_seconds)
    elif a.cmd=='export-features':
        count=export_package_features(a.function,a.registry,a.output,
            kronos_path=a.kronos_packages,tickssm_path=a.tickssm_packages,
            provenance=json.loads(a.provenance) if a.provenance else None)
        print(json.dumps({'function':f'F{a.function}','rows':count,'output':a.output}))
    elif a.cmd=='import-ledger':
        if not (a.decisions or a.trades): p.error('supply --decisions or --trades')
        import_ledger(a.root,a.decisions,a.trades)
    elif a.cmd=='export-rl':
        dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w') as f: json.dump(observation(a.root,a.trade,a.asof,a.functions),f,indent=2)
    elif a.cmd=='split-dataset': print(json.dumps(split_labeled(a.features,a.labels,a.output,a.embargo_ms)))
    elif a.cmd=='record-predictions':
        with open(a.predictions) as f: write_predictions(a.root,a.function,(json.loads(x) for x in f if x.strip()),a.model_version,a.contexts)
    elif a.cmd=='trade-outcome': print(json.dumps(outcome(a.root,a.trade,a.asof)))
    elif a.cmd in ('legacy-f4-assess','legacy-f5-assess'):
        with open(a.snapshot) as f: snap=json.load(f)
        if a.cmd=='legacy-f4-assess':
            from g1.f4_intelligence_v22 import assess_f4
            result=assess_f4(snap['dependency_records'],asof_ms=snap['asof_ms'],
                rhs1_trade_record=snap.get('rhs1_trade_record'),
                lhs5_execution_record=snap.get('lhs5_execution_record'),
                dependency_history=snap.get('dependency_history'),config=snap.get('config'))
            summary={'F4.1':result['F4.1']['flow_candle_concurrence'],
                'F4.2':result['F4.2']['aggression_proxy_dominance'],
                'F4.3':result['F4.3']['rejoin_assessment']}
        else:
            from g1.f5_intelligence_v22 import assess_f5
            result=assess_f5(snap['dependency_records'],asof_ms=snap['asof_ms'],
                rhs1_trade_record=snap.get('rhs1_trade_record'),
                lhs5_execution_record=snap.get('lhs5_execution_record'),
                dependency_history=snap.get('dependency_history'),config=snap.get('config'))
            summary={'F5.1':result['F5.1']['sl_management_state'],
                'F5.2':result['F5.2']['target_distance_status'],
                'F5.3':result['F5.3']['target_quantity_state']}
        dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'output':str(dest),'status':'legacy_v22_only',**summary}))
    elif a.cmd=='v23-route-packages':
        from g1.v23_dual_intelligence import route_packages
        with open(a.config) as f: cfg=json.load(f)
        with open(a.packages) as f: packages=json.load(f)
        result=route_packages(packages,now_ms=a.now_ms,allowed_symbols={cfg['symbol']} if cfg.get('symbol') else None)
        dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
    elif a.cmd=='v23-correction':
        from g1.v23_correction import record_correction
        with open(a.package) as f: package=json.load(f)
        correction_id=record_correction(a.root,a.symbol,a.model,a.timestamp_ms,a.observed_direction,package,a.correction_ms)
        print(json.dumps({'correction_id':correction_id}))
    elif a.cmd=='v23-status':
        from g1.v23_correction import calibration_status
        print(json.dumps(calibration_status(a.root,a.model),indent=2))
    elif a.cmd=='v23-predict':
        from g1.foundation_adapters import KronosAdapter,TickSSMAdapter
        with open(a.input) as f: window=json.load(f)
        adapter=KronosAdapter(checkpoint=a.config,symbol=a.symbol,horizon_seconds=a.horizon_seconds) if a.model=='Kronos' else TickSSMAdapter(checkpoint=a.config,symbol=a.symbol,horizon_seconds=a.horizon_seconds)
        package=adapter.predict(window,a.timestamp_ms)
        dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(package,indent=2)+'\n')
        print(json.dumps(package,indent=2))
    elif a.cmd=='train-foundation-adapter':
        from g1.foundation_training import train_output_adapter
        metrics=train_output_adapter(a.model,a.symbol,a.horizon_seconds,a.train,a.validation,
                                     a.output,a.epochs,a.learning_rate)
        print(json.dumps({'model':a.model,'symbol':a.symbol,
                          'horizon_seconds':a.horizon_seconds,
                          'adapter_checkpoint':a.output,'metrics':metrics}))
    elif a.cmd=='trajectories':
        from g1.trajectory_v15 import generate,backend_config
        if bool(a.backend_base)!=bool(a.backend_output): p.error('supply both backend arguments')
        with open(a.trajectory_config) as f: cfg=json.load(f)
        m=generate(cfg,a.output)
        if a.backend_base: backend_config(a.backend_base,a.output,a.backend_output)
        print(json.dumps(m,indent=2))
    elif a.cmd=='train':
        from train_master_v14 import main as train_main
        args=['--backend',a.backend,'--config',a.backend_config,'--output',a.output]
        if a.schedule: args+=['--schedule',a.schedule]
        if a.resume: args+=['--resume',a.resume]
        if a.epoch_0_manifest: args+=['--epoch-0-manifest',a.epoch_0_manifest]
        args+=['--epoch-0-epochs',str(a.epoch_0_epochs),'--epoch-0-learning-rate',str(a.epoch_0_learning_rate)]
        train_main(args)
    elif a.cmd=='check':
        from check_v14_wiring import run as check
        
        from g1.v24_architecture import audit_v24_architecture
        result=check()
        result['V24_active_architecture']=audit_v24_architecture()
        print(json.dumps(result,indent=2))

if __name__=='__main__': main()
