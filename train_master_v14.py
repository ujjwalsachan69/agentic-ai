#!/usr/bin/env python3
"""Generation 1 additive hierarchical training controller; Python 3.10+.

Existing architecture supplies a Backend adapter. This file does not modify it,
implement trading rewards, or fabricate data. Run --self-test for a mock smoke test.
"""
from __future__ import annotations
import argparse, dataclasses, importlib, inspect, json, os, random, shutil, tempfile
import hashlib
from pathlib import Path
from typing import Protocol, Any

FUNCTIONS = tuple(f'F{i}' for i in range(1, 8))
PAIRS = tuple(f'F{i}-F{i+1}' for i in range(1, 7))
MARL = ('entry', 'exit')
FOUNDATION_MODELS = ('Kronos', 'TickSSM3')

@dataclasses.dataclass(frozen=True)
class Schedule:
    warmup_cycles: int = 1
    joint_cycles: int = 10
    dnn_batches: int = 100
    rl_batches: int = 20
    marl_batches: int = 5
    batch_size: int = 256
    seed: int = 42
    # Periodic alternating stabilization: train higher levels with DNN frozen.
    freeze_dnn_every: int = 5
    def __post_init__(self):
        for field in dataclasses.fields(self):
            v = getattr(self, field.name)
            if type(v) is not int: raise ValueError(f'{field.name} must be an integer')
            if field.name != 'seed' and v < 0: raise ValueError(f'{field.name} must be nonnegative')
        if self.batch_size < 1: raise ValueError('batch_size must be positive')
        if self.dnn_batches < 1: raise ValueError('warmup requires DNN batches')

class Backend(Protocol):
    """Adapter to existing models, causal data sampler and portfolio simulator.

    train_batch updates ONLY the named model using training data; frozen models
    may produce decisions without gradients. Higher levels use current lower-level
    policies and must rebuild stale trajectories as required by their algorithm.
    evaluate uses validation only, with all parameters frozen. save/load persist
    all model, optimizer, RNG, sampler and replay state required for exact resume.
    """
    def train_batch(self, level: str, model: str, batch_size: int) -> dict: ...
    def evaluate(self, split: str) -> dict: ...
    def save(self, directory: Path) -> None: ...
    def load(self, directory: Path) -> None: ...

class Controller:
    STAGE_ORDER = ('foundation_adaptation','function_datasets','function_checkpoint_export',
                   'out_of_sample_decisions','function_rl_trajectories',
                   'function_rl_checkpoint_export','marl_trajectories','checkpoint_versions')
    def __init__(self, backend: Backend, schedule: Schedule, output: Path):
        self.backend, self.schedule, self.output = backend, schedule, output
        self.state = {'completed': 0, 'updates': {}, 'history': []}
        self.regeneration = getattr(backend, 'config', {}).get('regeneration', {})
        output.mkdir(parents=True, exist_ok=True)

    def _run_regeneration(self, stage: str, cycle: int, upstream: dict):
        """Run a configured stage command and require a cycle manifest output."""
        stages = self.regeneration.get('stages', {})
        spec = stages.get(stage)
        if spec is None:
            raise ValueError(f'regeneration stage {stage} is required for integrated cycles')
        argv = spec.get('command') if isinstance(spec, dict) else None
        manifest = Path(spec['manifest']) if isinstance(spec, dict) and spec.get('manifest') else None
        if not isinstance(argv, list) or not argv or manifest is None:
            raise ValueError(f'{stage}: command and manifest are required')
        import subprocess
        substitutions = {'cycle': str(cycle), 'output': str(self.output.resolve()),
                         'upstream_json': json.dumps(upstream, separators=(',', ':'))}
        command = [str(part).format(**substitutions) for part in argv]
        subprocess.run(command, check=True)
        if not manifest.is_file():
            raise FileNotFoundError(f'{stage}: command did not write {manifest}')
        record = json.loads(manifest.read_text(encoding='utf-8'))
        if record.get('cycle') != cycle or record.get('upstream') != upstream:
            raise ValueError(f'{stage}: output provenance does not match current upstream checkpoints')
        if record.get('stage') not in (None, stage):
            raise ValueError(f'{stage}: manifest stage identity mismatch')
        expected_dependencies={
            'function_datasets':'foundation',
            'function_checkpoint_export':'function_datasets',
            'out_of_sample_decisions':'functions',
            'function_rl_trajectories':'decisions',
            'function_rl_checkpoint_export':'function_rl_trajectories',
            'marl_trajectories':'function_rl',
        }
        dependency=expected_dependencies.get(stage)
        if dependency and not upstream.get(dependency):
            raise ValueError(f'{stage}: required latest upstream artifact {dependency} missing')
        if not record.get('source_data_hash') or type(record.get('timestamp_min_ms')) is not int or type(record.get('timestamp_max_ms')) is not int:
            raise ValueError(f'{stage}: source hash and timestamp boundaries are required')
        if record['timestamp_min_ms'] > record['timestamp_max_ms']:
            raise ValueError(f'{stage}: invalid timestamp boundaries')
        window=self.regeneration.get('walk_forward_windows',[])[cycle-1] if cycle>0 else None
        expected_ranges={
            'foundation_adaptation':('foundation_train_start_ms','foundation_train_end_ms'),
            'function_datasets':('function_train_start_ms','function_train_end_ms'),
            'out_of_sample_decisions':('function_prediction_start_ms','function_prediction_end_ms'),
            'function_rl_trajectories':('function_rl_train_start_ms','function_rl_train_end_ms'),
            'marl_trajectories':('marl_train_start_ms','marl_train_end_ms'),
        }
        if stage in expected_ranges and window is not None:
            start_key,end_key=expected_ranges[stage]
            if start_key not in window or record['timestamp_min_ms']<window[start_key] or record['timestamp_max_ms']>window[end_key]:
                raise ValueError(f'{stage}: generated timestamps fall outside the configured walk-forward window')
        if 'label_maturity_ms' in record and 'embargo_ms' in record:
            if record['timestamp_max_ms'] + int(record['label_maturity_ms']) + int(record['embargo_ms']) >= int(record.get('next_split_start_ms', 2**63-1)):
                raise ValueError(f'{stage}: label maturity and embargo cross the next split')
        return record

    def validate_integrated_contract(self):
        if not self.regeneration.get('enabled', False): return
        required={'foundation_adaptation','function_datasets','function_checkpoint_export',
                  'out_of_sample_decisions','function_rl_trajectories',
                  'function_rl_checkpoint_export','marl_trajectories','checkpoint_versions'}
        stages=self.regeneration.get('stages',{})
        missing=required-set(stages)
        if missing: raise ValueError('integrated regeneration missing stages: '+', '.join(sorted(missing)))
        for name,spec in stages.items():
            if not isinstance(spec,dict) or not isinstance(spec.get('command'),list) or not spec['command'] or not spec.get('manifest'):
                raise ValueError(f'{name}: command and manifest are required')
        if not self.regeneration.get('data_provider'):
            raise ValueError('integrated regeneration requires explicit historical data/label provider provenance')
        windows=self.regeneration.get('walk_forward_windows')
        if not isinstance(windows,list) or not windows:
            raise ValueError('integrated regeneration requires explicit walk_forward_windows')
        for index,window in enumerate(windows):
            required=('foundation_train_start_ms','foundation_train_end_ms','function_train_start_ms',
                      'function_train_end_ms','function_prediction_start_ms',
                      'function_prediction_end_ms','function_rl_train_start_ms','function_rl_train_end_ms',
                      'marl_train_start_ms','marl_train_end_ms','label_maturity_ms','embargo_ms')
            if any(type(window.get(key)) is not int for key in required):
                raise ValueError(f'walk_forward_windows[{index}]: integer boundaries required')
            if not (window['foundation_train_end_ms'] < window['function_train_end_ms']
                    < window['function_prediction_start_ms'] <= window['function_prediction_end_ms']
                    < window['function_rl_train_start_ms'] <= window['function_rl_train_end_ms']
                    < window['marl_train_start_ms'] <= window['marl_train_end_ms']):
                raise ValueError(f'walk_forward_windows[{index}]: windows are not strictly chronological')
            maturity=int(window['label_maturity_ms']); embargo=int(window['embargo_ms'])
            if maturity<0 or embargo<0: raise ValueError('label maturity and embargo must be nonnegative')
            if window['foundation_train_end_ms']+maturity+embargo>=window['function_train_end_ms']:
                raise ValueError(f'walk_forward_windows[{index}]: foundation labels cross function training')
            if window['foundation_train_start_ms']>=window['foundation_train_end_ms']:
                raise ValueError(f'walk_forward_windows[{index}]: invalid foundation training interval')
            if window['function_train_start_ms']>=window['function_train_end_ms']:
                raise ValueError(f'walk_forward_windows[{index}]: invalid function training interval')
            if window['function_train_end_ms']+maturity+embargo>=window['function_prediction_start_ms']:
                raise ValueError(f'walk_forward_windows[{index}]: function training labels cross OOS predictions')
            if window['function_prediction_end_ms']+maturity+embargo>=window['function_rl_train_start_ms']:
                raise ValueError(f'walk_forward_windows[{index}]: prediction period labels cross Function RL training')
            if window['function_rl_train_end_ms']+maturity+embargo>=window['marl_train_start_ms']:
                raise ValueError(f'walk_forward_windows[{index}]: Function RL outcomes cross MARL training')

    def _epoch_0(self, manifest_path: Path, epochs: int,
                 learning_rate: float):
        """Fit timestamped foundation output adapters before the V14 hierarchy."""
        from g1.foundation_training import train_output_adapter

        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema') != 'foundation_epoch_0_v1':
            raise ValueError('epoch-0 manifest schema must be foundation_epoch_0_v1')
        symbol = manifest.get('symbol')
        horizon = manifest.get('horizon_seconds')
        components = manifest.get('components')
        if not isinstance(symbol, str) or not symbol:
            raise ValueError('epoch-0 manifest requires symbol')
        if type(horizon) is not int or horizon <= 0:
            raise ValueError('epoch-0 manifest requires positive horizon_seconds')
        if not isinstance(components, dict) or set(components) != set(FOUNDATION_MODELS):
            raise ValueError('epoch-0 components must contain exactly Kronos and TickSSM3')
        if epochs < 1 or not 0 < learning_rate < float('inf'):
            raise ValueError('epoch-0 epochs and learning rate must be positive')

        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        record_path = self.output / 'epoch_0' / 'epoch_0.json'
        checkpoint_dir = record_path.parent / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        results = {}
        for model in FOUNDATION_MODELS:
            spec = components[model]
            if not isinstance(spec, dict):
                raise ValueError(f'{model}: epoch-0 component config must be an object')
            train_path = Path(spec['train'])
            validation_path = Path(spec['validation'])
            if not train_path.is_file() or not validation_path.is_file():
                raise FileNotFoundError(f'{model}: timestamped train and validation JSONL are required')
            destination = checkpoint_dir / f'{model}-{symbol}-{horizon}.pt'
            metrics = train_output_adapter(
                model, symbol, horizon, train_path, validation_path, destination,
                epochs=epochs, learning_rate=learning_rate,
            )
            results[model] = {
                'train': str(train_path), 'validation': str(validation_path),
                'train_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
                'validation_sha256': hashlib.sha256(validation_path.read_bytes()).hexdigest(),
                'checkpoint': str(destination), 'objective': 'normalized_forecast_target_mse',
                'metrics': metrics,
            }

        record = {'schema': 'master_v14_epoch_0_v1', 'manifest': str(manifest_path),
                  'manifest_sha256': manifest_hash, 'symbol': symbol,
                  'horizon_seconds': horizon, 'epochs': epochs,
                  'learning_rate': learning_rate, 'components': results}
        record_path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n',
                               encoding='utf-8')
        print(json.dumps({'stage': 'epoch_0', 'record': str(record_path),
                          'components': results}, allow_nan=False))
        return record

    def _restore_epoch_0(self, manifest_path: Path, epochs: int, learning_rate: float):
        record_path = self.output / 'epoch_0' / 'epoch_0.json'
        if not record_path.is_file():
            raise FileNotFoundError('resume requires the output epoch_0/epoch_0.json record')
        record = json.loads(record_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if (record.get('manifest_sha256') != digest or record.get('epochs') != epochs
                or record.get('learning_rate') != learning_rate):
            raise ValueError('epoch-0 manifest or training settings differ from checkpoint')
        for model in FOUNDATION_MODELS:
            component = record['components'][model]
            for split in ('train', 'validation'):
                path = Path(component[split])
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != component[f'{split}_sha256']:
                    raise ValueError(f'{model}: epoch-0 {split} dataset changed since checkpoint')
            checkpoint = Path(component['checkpoint'])
            if not checkpoint.is_file():
                raise FileNotFoundError(f'{model}: epoch-0 checkpoint missing: {checkpoint}')
        return record

    def _phase(self, level: str, names: tuple[str, ...], batches: int):
        for _ in range(batches):
            for name in names:
                metrics = self.backend.train_batch(level, name, self.schedule.batch_size)
                if not isinstance(metrics, dict): raise TypeError('backend metrics must be a dict')
                key = f'{level}/{name}'
                self.state['updates'][key] = self.state['updates'].get(key, 0) + 1

    def _checkpoint(self):
        target = self.output / f"cycle_{self.state['completed']:06d}"
        tmp = Path(tempfile.mkdtemp(prefix='.pending_', dir=self.output))
        try:
            self.backend.save(tmp / 'backend')
            (tmp / 'controller.json').write_text(json.dumps({
                'schedule': dataclasses.asdict(self.schedule), 'state': self.state
            }, indent=2, allow_nan=False), encoding='utf-8')
            if target.exists(): raise FileExistsError(target)
            os.replace(tmp, target)
        finally:
            if tmp.exists(): shutil.rmtree(tmp)
        return target

    def resume(self, path: Path):
        record = json.loads((path / 'controller.json').read_text(encoding='utf-8'))
        if record['schedule'] != dataclasses.asdict(self.schedule):
            raise ValueError('Schedule differs from checkpoint; start a new run or restore the original schedule')
        self.backend.load(path / 'backend')
        self.state = record['state']

    def run(self):
        s = self.schedule
        total = s.warmup_cycles + s.joint_cycles
        integrated = bool(self.regeneration.get('enabled', False))
        while self.state['completed'] < total:
            cycle = self.state['completed']
            upstream = self.state.get('latest_checkpoints', {})
            warmup = cycle < s.warmup_cycles
            joint_index = cycle - s.warmup_cycles + 1
            freeze = (not warmup and s.freeze_dnn_every > 0
                      and joint_index % s.freeze_dnn_every == 0)
            if hasattr(self.backend, 'set_individual_feedback'):
                self.backend.set_individual_feedback(not warmup)
            if not freeze: self._phase('dnn', FUNCTIONS, s.dnn_batches)
            if not warmup and integrated:
                foundation = self._run_regeneration('foundation_adaptation', cycle + 1, upstream)
                upstream = {'foundation': foundation.get('checkpoints', {})}
                datasets = self._run_regeneration('function_datasets', cycle + 1, upstream)
                if hasattr(self.backend, 'reload_function_datasets'):
                    self.backend.reload_function_datasets(datasets)
                else:
                    raise ValueError('backend must reload regenerated function datasets before training')
                self._phase('dnn', FUNCTIONS, s.dnn_batches)
                function_models = self._run_regeneration('function_checkpoint_export', cycle + 1,
                                                          {'foundation': upstream['foundation'],
                                                           'function_datasets': datasets.get('datasets', {})})
                upstream['functions'] = function_models.get('checkpoints', {})
                decisions = self._run_regeneration('out_of_sample_decisions', cycle + 1, upstream)
                upstream['decisions'] = decisions.get('decision_dataset')
                pair_data = self._run_regeneration('function_rl_trajectories', cycle + 1, upstream)
                upstream['function_rl_trajectories'] = pair_data.get('datasets', {})
                if hasattr(self.backend, 'reload_trajectory_datasets'):
                    self.backend.reload_trajectory_datasets(pair_data, levels=('function_rl',))
                self._phase('function_rl', PAIRS, s.rl_batches)
                pair_models = self._run_regeneration('function_rl_checkpoint_export', cycle + 1,
                                                     upstream)
                upstream['function_rl'] = pair_models.get('checkpoints', {})
                marl_data = self._run_regeneration('marl_trajectories', cycle + 1, upstream)
                upstream['marl_trajectories'] = marl_data.get('datasets', {})
                if hasattr(self.backend, 'reload_trajectory_datasets'):
                    self.backend.reload_trajectory_datasets(marl_data, levels=('marl',))
                self._phase('marl', MARL, s.marl_batches)
                self.state['latest_checkpoints'] = self._run_regeneration(
                    'checkpoint_versions', cycle + 1, upstream).get('checkpoints', upstream)
            elif not warmup:
                self._phase('function_rl', PAIRS, s.rl_batches)
                self._phase('marl', MARL, s.marl_batches)
            elif hasattr(self.backend, 'export_component_versions'):
                self.state['latest_checkpoints'] = self.backend.export_component_versions(
                    self.output / 'cycle_components' / f'{cycle + 1:06d}')
            metrics = self.backend.evaluate('validation')
            self.state['completed'] += 1
            self.state['history'].append({'cycle': self.state['completed'],
                'phase': 'warmup' if warmup else 'joint', 'dnn_frozen': freeze,
                'validation': metrics})
            path = self._checkpoint()
            print(json.dumps({'cycle': self.state['completed'], 'checkpoint': str(path),
                              'validation': metrics}, allow_nan=False))
        return self.state

class MockBackend:
    """Only for --self-test. Never use this for market training."""
    def __init__(self): self.updates = {}; self.evaluations = 0
    def train_batch(self, level, model, batch_size):
        assert batch_size > 0
        key = f'{level}/{model}'; self.updates[key] = self.updates.get(key, 0) + 1
        return {'mock': True}
    def evaluate(self, split):
        assert split == 'validation'; self.evaluations += 1
        return {'mock': True, 'evaluations': self.evaluations}
    def save(self, directory):
        directory.mkdir(); (directory / 'mock.json').write_text(json.dumps(self.__dict__))
    def load(self, directory): self.__dict__.update(json.loads((directory / 'mock.json').read_text()))

def self_test():
    s = Schedule(warmup_cycles=1, joint_cycles=2, dnn_batches=2, rl_batches=3,
                 marl_batches=1, batch_size=4, freeze_dnn_every=2)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d); b = MockBackend(); c = Controller(b, s, root)
        state = c.run()
        assert all(b.updates[f'dnn/{n}'] == 4 for n in FUNCTIONS)
        assert all(b.updates[f'function_rl/{n}'] == 6 for n in PAIRS)
        assert all(b.updates[f'marl/{n}'] == 2 for n in MARL)
        b2 = MockBackend(); c2 = Controller(b2, s, root)
        c2.resume(root / 'cycle_000003'); assert c2.run() == state
        assert b2.updates == b.updates and b2.evaluations == 3
        try:
            Controller(MockBackend(), Schedule(), root).resume(root / 'cycle_000003')
        except ValueError: pass
        else: raise AssertionError('schedule mismatch accepted')
    print('PASS: hierarchy, warmup, frozen DNN cycle, checkpoint and resume')

def epoch_0_self_test():
    """Exercise both independent epoch-0 objectives and checkpoint outputs."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        models = ('Kronos', 'TickSSM3')
        components = {}
        for model in models:
            train, validation = [], []
            for timestamp, value in ((0, .01), (100000, .02), (200000, .03),
                                     (400000, .04), (500000, .05)):
                package = {'model': model, 'symbol': 'TEST', 'timestamp': timestamp,
                           'horizon_seconds': 60, 'expected_return': value,
                           'expected_volatility': value + .01,
                           'expected_price_range': {'low': 100., 'high': 102.}}
                targets = {'realized_return': value * 1.5,
                           'realized_volatility': value + .02,
                           'realized_low': 99., 'realized_high': 103.}
                if model == 'TickSSM3':
                    package.update(predicted_order_flow_imbalance=value,
                                   jump_probability=.2)
                    targets.update(realized_order_flow_imbalance=value * 1.2,
                                   realized_jump=.3)
                row = {'package': package, 'targets': targets,
                       'label_end_ms': timestamp + 60000}
                (train if timestamp < 300000 else validation).append(row)
            paths = {}
            for split, rows_ in (('train', train), ('validation', validation)):
                path = root / f'{model}-{split}.jsonl'
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows_),
                                encoding='utf-8')
                paths[split] = str(path)
            components[model] = paths
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps({'schema': 'foundation_epoch_0_v1',
            'symbol': 'TEST', 'horizon_seconds': 60, 'components': components}),
            encoding='utf-8')
        controller = Controller(MockBackend(), Schedule(joint_cycles=0), root / 'run')
        record = controller._epoch_0(manifest, epochs=2, learning_rate=.001)
        assert set(record['components']) == set(models)
        assert all(Path(record['components'][model]['checkpoint']).is_file()
                   for model in models)
        assert record['components']['Kronos']['checkpoint'] != record['components']['TickSSM3']['checkpoint']
    print('PASS: epoch-0 timestamp validation, independent objectives and checkpoints')

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', default='v14_backend:create_backend', help='adapter factory as module:function')
    p.add_argument('--config', type=Path, help='JSON backend configuration')
    p.add_argument('--schedule', type=Path, help='JSON Schedule overrides')
    p.add_argument('--output', type=Path, default=Path('runs/master_v14'))
    p.add_argument('--resume', type=Path, help='completed cycle checkpoint directory')
    p.add_argument('--epoch-0-manifest', type=Path,
                   help='timestamped Kronos/TickSSM3 train and validation JSONL manifest')
    p.add_argument('--epoch-0-epochs', type=int, default=10)
    p.add_argument('--epoch-0-learning-rate', type=float, default=1e-4)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--epoch-0-self-test', action='store_true')
    a = p.parse_args(argv)
    if a.self_test: self_test(); return
    if a.epoch_0_self_test: epoch_0_self_test(); return
    if not a.config: p.error('--config required for real training')
    schedule = Schedule(**(json.loads(a.schedule.read_text()) if a.schedule else {}))
    random.seed(schedule.seed)
    if a.backend.count(':') != 1: p.error('--backend must be module:function')
    module, name = a.backend.split(':', 1)
    factory = getattr(importlib.import_module(module), name)
    try:
        inspect.signature(factory).bind(json.loads(a.config.read_text()), schedule.seed)
    except TypeError as exc:
        p.error(f'backend factory must accept (config, seed): {exc}')
    backend = factory(json.loads(a.config.read_text()), schedule.seed)
    for method in ('train_batch', 'evaluate', 'save', 'load'):
        if not callable(getattr(backend, method, None)):
            p.error(f'backend missing required callable: {method}')
    controller = Controller(backend, schedule, a.output)
    controller.validate_integrated_contract()
    if a.epoch_0_manifest:
        if a.resume:
            controller._restore_epoch_0(a.epoch_0_manifest, a.epoch_0_epochs,
                                        a.epoch_0_learning_rate)
        else:
            controller._epoch_0(a.epoch_0_manifest,
                                a.epoch_0_epochs, a.epoch_0_learning_rate)
    if a.resume: controller.resume(a.resume)
    controller.run()

if __name__ == '__main__': main()
