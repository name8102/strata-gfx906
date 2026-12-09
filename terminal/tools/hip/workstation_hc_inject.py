#!/usr/bin/env python3
"""Capture and replay the Workstation Prefill HC inject against the archived control."""

import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
from types import SimpleNamespace

from workstation_dense import RECORDS, fixture, read, run, workstation, write


REF = Path('/data/llm-reference')
CONTROL = REF / 'stage-i-perf/dense-build/strata-qkv-f32'
CONTROL_COMMIT = '8458f69a3a44d09716c0ff74b863b88914f783c'
CONTROL_HASH = 'cd9ee8b113ae4d7f9ba924ea07934a54b397998ab96e9f3780f3e3bf6343800c'


def sha256(path):
    with Path(path).open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def operator(args, record, cap):
    if sha256(CONTROL) != CONTROL_HASH:
        raise ValueError('archived control executable has changed')
    capture = args.out / 'capture'
    capture.mkdir()
    fixture(SimpleNamespace(executable=CONTROL, out=capture, table=None,
                            shapes=('hc-inject',), timeout=args.timeout), record, cap)
    prefix = capture / 'run/hc-inject'
    meta = read(prefix.with_suffix('.json'))
    t, n, k, pitch = (meta[key] for key in ('T', 'N', 'K', 'ldc'))
    if (t, n, k, pitch) != (8192, 4, 8192, 8) or meta['output'] != 'f16':
        raise ValueError('expected the four-stream FP16 inject projection fixture')
    table = record['conditions']['rocblas_tuning']['path']
    for rows in (t, t - 1):
        out = args.out / f'replay-{rows}'
        run(out, args.executable, [prefix, t, k, table, rows], args.timeout, cap)
    write(args.out / 'operator.json', summarize_operator(args.out))


def summarize_operator(archive):
    """Reconstruct the index from completed runs without opening the GPU."""
    stage = read(archive / 'stage.json')
    if (stage['task_id'], stage['stage'], stage['power_limit_w']) != ('stage-ii-c', 'operator', 125):
        raise ValueError('not a Stage II HC inject operator archive')
    capture = archive / 'capture/run'
    prefix = capture / 'hc-inject'
    fixtures = read(capture / 'fixtures.json')
    for suffix, expected in fixtures['hc-inject']['sha256'].items():
        if sha256(prefix.with_suffix(suffix)) != expected:
            raise ValueError(f'fixture identity mismatch: {prefix}{suffix}')
    table = read(RECORDS / 'model.json')['conditions']['rocblas_tuning']
    if sha256(table['path']) != table['sha256']:
        raise ValueError('archived tuning table changed')

    def verify(run_path, expected_exe):
        command = read(run_path / 'command.json')
        samples = read(run_path / 'hardware.json')
        if (read(run_path / 'process.json')['returncode'] != 0 or command['executable_sha256'] != expected_exe or
                not samples or any(s['power_cap_microwatts'] != 125_000_000 for s in samples)):
            raise ValueError(f'unsuccessful run or identity mismatch: {run_path}')
        return command['argv'], {'peak_sampled_vram_bytes': max(s['vram_bytes'] for s in samples),
                                 'hardware_samples': len(samples)}

    capture_argv, capture_hardware = verify(capture, CONTROL_HASH)
    if capture_argv[capture_argv.index('--rocblas-tuning') + 1] != table['path']:
        raise ValueError('capture tuning table mismatch')
    results = {}
    for rows in (8192, 8191):
        out = archive / f'replay-{rows}'
        argv, hardware = verify(out, stage['executable_sha256'])
        measurement = read(out / 'stdout')
        if argv[-5:] != [str(prefix), '8192', '8192', table['path'], str(rows)] or measurement['rows'] != rows:
            raise ValueError(f'replay arguments do not match fixture: {out}')
        results[rows] = {'measurement': measurement, **hardware}
    return {'stage': stage, 'raw_archive': str(archive), 'control_commit': CONTROL_COMMIT,
            'control_executable_sha256': CONTROL_HASH, 'capture': fixtures, 'capture_hardware': capture_hardware,
            'table_sha256': table['sha256'], 'results': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=lambda p: Path(p).resolve(strict=True), help='replay_hc_inject executable')
    parser.add_argument('out', type=lambda p: Path(p).resolve())
    parser.add_argument('--commit', required=True, help='full commit used to build the replay executable')
    parser.add_argument('--timeout', type=int, default=150, help='per-run timeout in seconds')
    args = parser.parse_args()
    if len(args.commit) != 40 or any(c not in '0123456789abcdef' for c in args.commit) or args.timeout <= 0:
        parser.error('expected a full commit hash and a positive timeout')
    if args.out.parent != REF or not args.out.name.startswith('stage-ii-c-'):
        parser.error('use a new /data/llm-reference/stage-ii-c-* output directory')
    if shutil.disk_usage(REF).free < 4 * 1024**3:
        parser.error('need at least 4 GiB free in the run archive filesystem')
    record = read(RECORDS / 'model.json')
    with workstation() as cap:
        args.out.mkdir()
        write(args.out / 'stage.json', {'task_id': 'stage-ii-c', 'stage': 'operator', 'commit': args.commit,
                                       'executable': str(args.executable), 'executable_sha256': sha256(args.executable),
                                       'power_limit_w': 125})
        operator(args, record, cap)


if __name__ == '__main__':
    main()
