#!/usr/bin/env python3
"""Tune and compare Workstation Prefill GEMMs without changing model inputs or references."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time


RECORDS = Path(__file__).resolve().parents[3] / 'docs/workstation-results/precision-i'
GPU = Path('/sys/bus/pci/devices/0000:19:00.0')
# Observed full-chunk FP16 GEMMs (N,K,LDC in half elements), not packed view sizes.
# GDN and QSA share the output shape; QSA K/V and shared gate/up share selectors.
SHAPES = {
    'gdn-qkv': (8192, 2048, 8192, 0), 'attention-out': (2048, 4096, 4096, 0),
    'hc-down': (256, 8192, 512, 0), 'hc-up': (8192, 256, 16384, 0),
    'hc-inject': (4, 8192, 8, 0), 'gdn-gate': (4096, 2048, 8192, 0),
    'gdn-alpha': (32, 2048, 128, 0), 'shared-gate': (512, 2048, 512, 0),
    'shared-down': (2048, 512, 4096, 0), 'qsa-query': (8192, 2048, 16384, 3),
    'qsa-kv': (512, 2048, 1024, 3), 'qsa-index-key': (128, 2048, 256, 3),
}
FOCUS = ('gdn-qkv', 'attention-out', 'hc-down')
TRACE = re.compile(r'prefill gemm: (\w+) (f\S+) solution=(-?\d+) status=(\d+) T=(\d+) N=(\d+) K=(\d+) ldc=(\d+)')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write('\n')


def options(command):
    # Exact arguments from the fixed-token baseline, without diagnostics or output paths.
    saved = command['run']['argv']
    flags = ('--pack', '--native', '--ple-gguf', '--expert-profile', '--max-context',
             '--kv-resident', '--vram-reserve-mib')
    return [part for flag in flags for part in (flag, saved[saved.index(flag) + 1])]


def verified_cases(record):
    from score_workstation_logits import sha256
    cases = record['logit_baseline']
    for case in cases.values():
        ref = case['metrics']['reference']
        if sha256(Path(ref['path']) / 'manifest.json') != ref['manifest_sha256']:
            raise ValueError(f"reference manifest changed: {ref['path']}")
        for item in case['metrics']['tokens'].values():
            if sha256(Path(item['path'])) != item['sha256']:
                raise ValueError(f"token file changed: {item['path']}")
        for flag, value in zip(options(case)[::2], options(case)[1::2], strict=True):
            if flag in ('--pack', '--native', '--ple-gguf', '--expert-profile'):
                Path(value).resolve(strict=True)
    return cases


@contextmanager
def workstation():
    cap, = GPU.glob('hwmon/hwmon*/power1_cap')
    with open(os.open('/tmp/mi50.lock', os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644), 'rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        service = subprocess.check_output(['systemctl', 'show', '-p', 'ActiveState', '--value',
                                           'strata.service'], text=True).strip()
        idle = int((GPU / 'mem_info_vram_used').read_text()) < 100_000_000
        if service != 'inactive' or int(cap.read_text()) != 125_000_000 or not idle:
            raise RuntimeError(f'expected inactive strata.service and idle MI50 at 125 W (service: {service})')
        yield cap


def run(out, exe, args, seconds, cap):
    from score_workstation_logits import sha256
    out.mkdir()
    env = {key: os.environ[key] for key in ('PATH', 'HOME')}
    argv = ['timeout', '--kill-after=10s', str(seconds), 'numactl', '--cpunodebind=0', '--membind=0', str(exe), *map(str, args)]
    write(out / 'command.json', {'argv': argv, 'environment': env, 'executable_sha256': sha256(exe),
                                 'timeout_seconds': seconds})
    stopped = threading.Event()
    samples = []

    def sample():
        fields = {'vram_bytes': GPU / 'mem_info_vram_used', 'power_cap_microwatts': cap}
        fields.update({key: path for key, path in {
            'power_microwatts': cap.with_name('power1_input'), 'gpu_busy_percent': GPU / 'gpu_busy_percent',
            'edge_millicelsius': cap.with_name('temp1_input'), 'core_hz': cap.with_name('freq1_input'),
            'hbm_hz': cap.with_name('freq2_input'),
        }.items() if path.exists()})
        while not stopped.is_set():
            samples.append({'time_unix_ns': time.time_ns(), **{key: int(path.read_text()) for key, path in fields.items()}})
            stopped.wait(0.25)

    worker = threading.Thread(target=sample)
    start = time.monotonic()
    rc = None
    worker.start()
    try:
        with (out / 'stdout').open('x') as stdout, (out / 'stderr').open('x') as stderr:
            with subprocess.Popen(argv, env=env, stdout=stdout, stderr=stderr, start_new_session=True) as proc:
                try:
                    rc = proc.wait()
                finally:
                    if proc.poll() is None:
                        # Signal timeout's group. It escalates after its --kill-after interval.
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        rc = proc.wait()
    finally:
        stopped.set()
        worker.join()
        write(out / 'hardware.json', samples)
        write(out / 'process.json', {'elapsed_seconds': time.monotonic() - start, 'returncode': rc})
    if rc or not samples or any(s['power_cap_microwatts'] != 125_000_000 for s in samples):
        raise RuntimeError(f'run failed or power cap changed: {out}')
    return {'peak_sampled_vram_bytes': max(s['vram_bytes'] for s in samples), 'hardware_samples': len(samples)}


def load_table(path):
    lines = [line.split('#', 1)[0].split() for line in path.read_text().splitlines()]
    (magic, arch, version), *data = [line for line in lines if line]
    if arch != 'gfx906' or magic not in ('STRATA_ROCBLAS_TUNING_V1', 'STRATA_ROCBLAS_TUNING_V2'):
        raise ValueError(f'expected a gfx906 V1/V2 table: {path}')
    rows = {}
    for mode, n, k, pitch, t, sol in data:
        key = mode, int(n), int(k), int(pitch) * (2 if magic.endswith('V1') else 1), int(t)
        if key in rows or mode not in ('f16o', 'f16c'):
            raise ValueError(f'invalid tuning key: {key}')
        rows[key] = None if sol == 'default' else int(sol)
    return version, rows


def write_table(path, version, rows):
    with path.open('x') as out:
        print('STRATA_ROCBLAS_TUNING_V2 gfx906', version, file=out)
        for key, solution in sorted(rows.items()):
            print(*key, 'default' if solution is None else solution, file=out)


def tune(args, record, cap):
    from score_workstation_logits import sha256
    table = Path(record['conditions']['rocblas_tuning']['path'])
    if sha256(table) != record['conditions']['rocblas_tuning']['sha256']:
        raise ValueError('archived tuning table changed')
    version, control = load_table(table)
    requested = {}
    for name in args.shapes:
        n, k, pitch, _ = SHAPES[name]
        for t in args.tokens:
            requested[(t, n, k, pitch)] = name
            if name == 'hc-down':
                requested[(t, n, k, n)] = 'hc-down-compact'
    rows = {}
    for (t, n, k, pitch), name in requested.items():
        out = args.out / f'{name}-{t}'
        source = out / 'synthetic.v2'
        run(out, args.executable, ['--compute', 'f32', '--case', f'{t},{n},{k},{pitch}',
                                   '--tuning-out', source], args.timeout, cap)
        actual_version, selections = load_table(source)
        key = ('f16o', n, k, pitch, t)
        if actual_version != version or set(selections) != {key}:
            raise ValueError(f'unexpected tuning result: {source}')
        log = (out / 'stdout').read_text()
        default_ms = float(re.search(r'^case .* default_ms=(\S+)', log, re.M)[1])
        measured = [{'solution': int(sol), 'ms': float(ms), 'gain': float(gain),
                     'relative_l2': float(l2), 'max_abs': float(max_abs), 'padding_writes': int(padding),
                     'result': result}
                    for sol, ms, gain, l2, max_abs, padding, result in re.findall(
                        r'^  solution=(-?\d+) ms=(\S+) gain=(\S+) relative_l2=(\S+) max_abs=(\S+) padding_writes=(\d+) (.+)$',
                        log, re.M)]
        write(out / 'tuning.json', {'T': t, 'N': n, 'K': k, 'ldc': pitch, 'accumulator': 'f32', 'output': 'f16',
                                  'rocblas': version, 'default_ms': default_ms, 'selected_solution': selections[key],
                                  'operands': 'synthetic', 'measured_solutions': measured})
        rows.update(selections)
    # The engine uses nearest T. Do not introduce new solutions for unmeasured T.
    for mode, n, k, pitch, t in list(rows):
        for neighbor in (t - 1, t + 1):
            if neighbor > 0:
                rows.setdefault((mode, n, k, pitch, neighbor), None)
    write_table(args.out / 'candidate.v2', version, control | rows)


def model_paths(case):
    metrics = case['metrics']
    return tuple(Path(metrics['tokens'][key]['path']) for key in ('prompt', 'follow'))


def fixture(args, record, cap):
    from score_workstation_logits import sha256
    case = verified_cases(record)['calibration']
    prompt, _ = model_paths(case)
    out = args.out / 'run'
    params = options(case) + ['--tokens-file', prompt, '--logits-file', out / 'logits.f32', '--trace-gemm']
    add_table(params, args.table, record)
    for name in args.shapes:
        params += ['--gemm-fixture', out / name, '--gemm-fixture-shape', ','.join(map(str, (8192, *SHAPES[name])))]
    run(out, args.executable, params, args.timeout, cap)
    write(out / 'fixtures.json', {name: {'meta': read(out / f'{name}.json'), 'sha256': {
        suffix: sha256(out / f'{name}{suffix}') for suffix in ('.x.f16', '.w.f16', '.y')
    }} for name in args.shapes})


def replay(args, record, cap):
    import numpy as np
    from replay_workstation_precision import error
    from score_workstation_logits import sha256
    version, table = load_table(args.table or Path(record['conditions']['rocblas_tuning']['path']))
    for base in args.fixtures:
        file = lambda suffix: base.with_name(base.name + suffix)
        meta = read(file('.json'))
        t, n, k, pitch = (meta[key] for key in ('T', 'N', 'K', 'ldc'))
        if (meta['rocblas'] != version or meta['lda'] != k or meta['ldb'] != k or meta['beta'] != 0 or
                set(meta['alignment_bytes'].values()) != {256} or meta['output'] != 'f16' or
                meta['activation_operand'] != 'f16' or meta['weight_operand'] != 'f16'):
            raise ValueError(f'fixture does not match the aligned FP16 replay contract: {base}')
        out = args.out / base.name
        out.mkdir()
        ids = np.linspace(0, t - 1, min(args.sample, t), dtype=int)
        x = np.memmap(file('.x.f16'), '<f2', 'r', shape=(t, k))[ids].astype('f8')
        w = np.memmap(file('.w.f16'), '<f2', 'r', shape=(n, k)).astype('f8')
        exact = x @ w.T
        rounded = exact.astype('f2').astype('f8')
        contract = {'fixture': meta, 'sample_token_rows': ids.tolist(), 'source': str(base),
                    'sha256': {s: sha256(file(s)) for s in ('.x.f16', '.w.f16', '.y')}, 'trials': []}
        captured = np.memmap(file('.y'), '<f2', 'r', shape=(t, n))[ids]
        contract['captured_vs_exact'] = error(exact, captured)
        contract['fp16_rounding_only'] = error(exact, rounded)
        pitches = ((pitch, 'inplace'), (n, 'compact')) if (n, k, pitch) == (256, 8192, 512) else ((pitch, ''),)
        trials = [(n, 'default-f32-out', 0, '')]
        for ldc, convert in pitches:
            for mode in ('f16c', 'f16o'):
                trials.append((ldc, f'default-{mode}', 0, convert))
                choices = {table.get((mode, n, k, ldc, t))}
                if meta['mode'] == f'tuned-{mode}' and ldc == pitch:
                    choices.add(meta['solution'])
                for solution in sorted(choices - {None}):
                    trials.append((ldc, f'tuned-{mode}', solution, convert))
        for ldc, mode, solution, convert in trials:
            trial = out / f'{ldc}-{mode}-{solution}'
            path = trial / 'output.y'
            params = [t, n, k, ldc, mode, solution, file('.x.f16'), file('.w.f16'), path]
            hardware = run(trial, args.executable, params + ([convert] if convert else []), args.timeout, cap)
            if f'rocblas={version}' not in (trial / 'stderr').read_text().splitlines():
                raise ValueError(f'replay rocBLAS version differs from fixture: {trial}')
            f32_gemm = mode == 'default-f32-out'
            dtype = '<f4' if convert or f32_gemm else '<f2'
            if path.stat().st_size != t * n * np.dtype(dtype).itemsize:
                raise ValueError(f'invalid replay output size: {path}')
            got = np.memmap(path, dtype, 'r', shape=(t, n))[ids].astype('f8')
            timings = {name: float(ms) for name, ms, unit in (line.split() for line in (trial / 'stdout').read_text().splitlines())
                       if unit == 'ms'}
            contract['trials'].append({'ldc': ldc, 'selection': mode.split('-')[0], 'solution': solution,
                'accumulator': 'f16' if mode.endswith('f16c') else 'f32', 'gemm_output': 'f32' if f32_gemm else 'f16',
                'conversion': convert or None, 'saved_dtype': dtype, 'timing_ms': timings, 'sha256': sha256(path),
                'vs_exact_operands': error(exact, got), 'vs_rounded_output': error(exact.astype('f4') if f32_gemm else rounded, got),
                'vs_capture': error(captured.astype('f8'), got), **hardware})
        write(out / 'replays.json', contract)


def add_table(params, table, record):
    from score_workstation_logits import sha256
    old = record['conditions']['rocblas_tuning']
    table = table or Path(old['path'])
    digest = sha256(table)
    if str(table) == old['path'] and digest != old['sha256']:
        raise ValueError('archived tuning table changed')
    params += ['--rocblas-tuning', table]
    return {'path': str(table), 'sha256': digest}


def slice_boundary(raw, aligned, rows):
    # The split CLI writes a prediction after Prefill at position 8190.
    # Discard only that row. The next row is now the original prompt boundary.
    row_bytes, rest = divmod(raw.stat().st_size, rows + 1)
    if rest or not row_bytes or row_bytes % 4:
        raise ValueError('invalid split logits size')
    with raw.open('rb') as src, aligned.open('xb') as dst:
        import shutil
        src.seek(row_bytes)
        shutil.copyfileobj(src, dst, length=1 << 20)


def route_changes(before, after):
    import numpy as np
    a, b = (read(path / 'fixture.json') for path in (before, after))
    keys = ('layer', 'first', 'rows', 'routes', 'experts')
    if any(a[key] != b[key] for key in keys):
        raise ValueError('expert fixture positions or geometry differ')
    data = [np.fromfile(p / 'experts.i32', '<i4').reshape(a['rows'], a['routes']) for p in (before, after)]
    return {'baseline': str(before), 'layer': a['layer'], 'first_position': a['first'],
            'missing_experts_by_position': [len(set(x) - set(y)) for x, y in zip(*data, strict=True)],
            'changed_ranks_by_position': (data[0] != data[1]).sum(axis=1).tolist()}


def model(args, record, cap):
    from score_workstation_logits import compare
    cases = verified_cases(record)
    for name, case in cases.items():
        if args.cases and name not in args.cases:
            continue
        prompt, follow = model_paths(case)
        scores = case['metrics']
        schedules = [('w1', 1), *([('w8', 8), ('split', 1)] if name == 'calibration' else [])]
        for schedule, width in schedules:
            if args.schedules and schedule not in args.schedules:
                continue
            for arm, exe, table in [('control', args.control, None), ('candidate', args.executable, args.table)]:
                if exe is None:
                    continue
                out = args.out / f'{name}-{schedule}-{arm}'
                raw = out / 'logits.f32'
                params = options(case)
                tuning = add_table(params, table, record)
                p, f = prompt, follow
                if schedule == 'split':
                    p, f = args.out / f'{name}.split.prompt', args.out / f'{name}.split.follow'
                    if arm == 'control' or args.control is None:
                        tokens = prompt.read_text().split()
                        with p.open('x') as part:
                            part.write('\n'.join(tokens[:-1]) + '\n')
                        with f.open('x') as part:
                            part.write(tokens[-1] + '\n' + follow.read_text())
                params += ['--window-width', width, '--tokens-file', p, '--follow-file', f, '--logits-file', raw]
                route_fixture = args.trace and name == 'calibration' and schedule == 'w1' and arm == 'candidate'
                if args.trace:
                    params += ['--trace-gemm']
                if route_fixture:
                    params += ['--moe-fixture', out / 'moe-L0', '--moe-fixture-layer', 0]
                hardware = run(out, exe, params, args.timeout, cap)
                if schedule == 'split':
                    aligned = out / 'aligned.f32'
                    slice_boundary(raw, aligned, scores['tokens']['follow']['count'] + 1)
                else:
                    aligned = raw
                score, rows = compare(Path(scores['reference']['path']), aligned, prompt, follow, (5, 10))
                control_path = args.out / f'{name}-{schedule}-control' / 'score.json'
                paired = read(control_path) if arm == 'candidate' and control_path.is_file() else None
                changes = route_changes(Path(record['raw_artifact_directory']) / 'moe-L0', out / 'moe-L0') if route_fixture else None
                stdout, stderr = ((out / filename).read_text() for filename in ('stdout', 'stderr'))
                perf = re.search(r'Prefill with workspace loan and final head: (\d+) tokens in (\S+) s \((\S+) tok/s\); (\d+) reused', stdout)
                window = re.search(r'(Graph|Eager) T=(\d+) fixed-token Window: (\d+) tokens in (\S+) s \((\S+) tok/s\)', stdout)
                experts = re.search(r'(\d+)/(\d+) resident experts', stdout)
                if not all((perf, window, experts)):
                    raise ValueError(f'expected Prefill, Window, and expert statistics in {out}')
                trace = Counter(tuple(m.groups()) for m in TRACE.finditer(stderr))
                write(out / 'score.json', {'score': score, 'same_schedule_control': paired and {
                      key: paired[key] for key in ('prefill', 'fixed_window', 'experts', 'peak_sampled_vram_bytes', 'tuning_table')
                  } | {'summary': paired['score']['summary']} if paired else None,
                      'sampled_expert_route_changes': changes,
                      'archived_stage_i_t1': scores['summary'] if schedule == 'w1' else None,
                      'archived_043_fp32_router': record['historical_043f05566_fp32_router_control']['runs'][name]['results']
                      if schedule == 'w1' else None, 'tuning_table': tuning, 'diagnostic_timing': args.trace,
                      'prefill': {'tokens': int(perf[1]), 'seconds': float(perf[2]), 'tokens_per_second': float(perf[3]), 'reused': int(perf[4])},
                      'fixed_window': {'execution': window[1], 'width': int(window[2]), 'tokens': int(window[3]),
                                       'seconds': float(window[4]), 'tokens_per_second': float(window[5])},
                      'experts': {'resident': int(experts[1]), 'total': int(experts[2])}, **hardware,
                      'gemm_dispatch_counts': [{'path': path, 'mode': mode, 'solution': int(sol), 'status': int(status),
                                                'T': int(t), 'N': int(n), 'K': int(k), 'ldc': int(ldc), 'calls': count}
                                               for (path, mode, sol, status, t, n, k, ldc), count in sorted(trace.items())]})
                write(out / 'rows.json', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, callback, seconds in [('tune', tune, 90), ('fixture', fixture, 240), ('replay', replay, 45), ('model', model, 180)]:
        cmd = commands.add_parser(name)
        cmd.set_defaults(callback=callback)
        cmd.add_argument('executable', type=lambda p: Path(p).resolve(strict=True))
        cmd.add_argument('out', type=lambda p: Path(p).resolve())
        cmd.add_argument('--timeout', type=int, default=seconds, help='per process, in seconds')
        if name != 'tune':
            cmd.add_argument('--table', type=lambda p: Path(p).resolve(strict=True), help='defaults to archived table')
        if name in ('tune', 'fixture'):
            cmd.add_argument('--shapes', nargs='+', choices=SHAPES, default=FOCUS if name == 'tune' else tuple(SHAPES))
        if name == 'tune':
            cmd.add_argument('--tokens', type=int, nargs='+', default=(8192,))
        if name == 'replay':
            cmd.add_argument('fixtures', type=lambda p: Path(p).resolve(), nargs='+', help='GEMM fixture prefixes')
            cmd.add_argument('--sample', type=int, default=16, help='token rows evaluated by FP64, not GPU rows')
        if name == 'model':
            cmd.add_argument('--control', type=lambda p: Path(p).resolve(strict=True), help='fresh paired base executable')
            cmd.add_argument('--cases', nargs='+', choices=('calibration', 'heldout-prose', 'heldout-code-math'))
            cmd.add_argument('--schedules', nargs='+', choices=('w1', 'w8', 'split'))
            cmd.add_argument('--trace', action='store_true', help='separate diagnostic run: time is not throughput evidence')
    args = parser.parse_args()
    if args.timeout < 1 or getattr(args, 'sample', 1) < 1 or min(getattr(args, 'tokens', (1,))) < 1:
        parser.error('timeout, sample size, and token widths must be positive')
    record = read(RECORDS / 'model.json')
    if args.out.is_relative_to('/data/llm-reference/runs') or args.out.is_relative_to(record['raw_artifact_directory']):
        parser.error('output must be outside the reference and Stage I archives')
    with workstation() as cap:
        args.out.mkdir()
        args.callback(args, record, cap)


if __name__ == '__main__':
    main()
