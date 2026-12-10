#!/usr/bin/env python3
"""Require identical real QSA replay bytes, state, and allocation with and without prepack."""

import argparse
import json
from pathlib import Path
import re

from run_workstation_perf import sha256


def check(control, candidate):
    arms = (control, candidate)
    records = [json.loads((p / 'run.json').read_text()) for p in arms]
    results = [json.loads((p / 'result.json').read_text()) for p in arms]
    for record, result in zip(records, results, strict=True):
        if record['case'] != 'qsa8k' or result['exit_code'] or not result['all_sampled_caps_125w']:
            raise ValueError('expected a successful 125 W qsa8k replay in both arms')
    for key in ('model_artifacts', 'pack_index_sha256', 'tuning_sha256', 'prompt_sha256',
                'follow_sha256', 'restore_sha256', 'gpu_bdf'):
        if records[0][key] != records[1][key]:
            raise ValueError(f'replay identity differs: {key}')
    logs = [(p / 'engine.log').read_text() for p in arms]
    for log, score in zip(logs, ('fdot2-f16/f32', 'fdot2-packed-f16/f32'), strict=True):
        found = re.findall(r'^operator phase=prefill layer=(\d+) qsa .*? score=(\S+)', log, re.M)
        if found != [(str(i), score) for i in range(3, 40, 4)]:
            raise ValueError(f'expected {score} at all ten Prefill QSA layers')
    restored = records[0]['restore_sha256'] is not None
    rows, reused = (4099, 4093) if restored else (8192, 0)
    snapshots = []
    for log in logs:
        if f'Prefill with workspace loan and final head: {rows} tokens' not in log or f'; {reused} reused; ' not in log:
            raise ValueError('unexpected Prefill extent or snapshot reuse')
        if 'Rejected first window (8 tokens); effective state unchanged' not in log:
            raise ValueError('missing Window rollback check')
        state = re.search(r'^Effective state: ([0-9a-f]+)$', log, re.M)
        storage = re.search(r'^Planned INT8 sequence storage: (.+)$', log, re.M)
        experts = re.search(r'(\d+)/10240 resident experts', log)
        if not state or not storage or not experts or experts[1] != '10240':
            raise ValueError('missing state/storage evidence or not all experts resident')
        snapshots.append((state[1], storage[1]))
    if snapshots[0] != snapshots[1]:
        raise ValueError('effective state or sequence allocation differs')
    names = ['logits.f32']
    if not restored:
        names += ['qsa/fixture.json', 'qsa/selected.i32', 'qsa/index-k.f32', 'qsa/index-q.f32', 'qsa/attention.f32']
        names += [f'qsa/score-{pos}.f32' for pos in range(8184, 8192)]
    digests = {}
    for name in names:
        a, b = (p / name for p in arms)
        if a.stat().st_size <= 0 or a.stat().st_size != b.stat().st_size or sha256(a) != sha256(b):
            raise ValueError(f'missing or unequal captured bytes: {name}')
        digests[name] = {'bytes': a.stat().st_size, 'sha256': sha256(a)}
    if digests['logits.f32']['bytes'] != 33 * 248320 * 4:
        raise ValueError('expected one Prefill and 32 fixed Window logit rows')
    return {'restored_prefix': reused, 'effective_fingerprint': snapshots[0][0], 'sequence_storage': snapshots[0][1],
            'same_bytes': digests, 'arm_sampled_peak_vram_bytes': [r['peak_sampled_vram_bytes'] for r in results],
            'arm_executables': [{k: r[k] for k in ('source_commit', 'executable_sha256')} for r in records]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('control', type=Path)
    p.add_argument('candidate', type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.control, a.candidate), indent=2))


if __name__ == '__main__':
    main()
