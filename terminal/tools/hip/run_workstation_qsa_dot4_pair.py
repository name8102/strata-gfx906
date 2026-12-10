#!/usr/bin/env python3
"""Run one cold non-tiled 256K DFlash2 control/candidate pair, not the server."""

import argparse
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

from run_workstation_perf import GPU, sha256
from summarize_workstation_perf import cli
from workstation_dense import read, run, workstation, write

REF = Path('/data/llm-reference')
FINAL = REF / 'stage-ii-final-pair/draft-final/run.json'
FINAL_SHA = 'ea7b00910707d33996a95e675e57bcf7fc05cfe3b39b7a050fa886604f5a247f'
CONTROL = '565d13833059c2b9c6d1a559279983d328eda245'
CONTROL_TREE = '7a086b005bf19d756c0dc9ae010a936e11b8842b'
PROMPT = REF / 'strata-http.AM67IYet/paired/history-261888.tokens'
PROMPT_SHA = '6e81500c3b091cbc5b89c320f08da42c787d817c13572567b7a6693886b4d504'
DRAFT_SHA = 'd6676db4a3979dc9ab930a7caec7c83928e9063f259180e05d90ca2d3b48e629'
EXPECTED_KV = (262144, 32768, 752026112, 2768240640)


def check(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f'identity changed: {path}: {actual}')
    return actual


def idle(cap):
    state = subprocess.check_output(['systemctl', 'show', '-p', 'ActiveState', '--value', 'strata.service'],
                                    text=True).strip()
    if (state != 'inactive' or int(cap.read_text()) != 125_000_000
            or int((GPU / 'mem_info_vram_used').read_text()) >= 100_000_000
            or int((GPU / 'gpu_busy_percent').read_text()) != 0):
        raise RuntimeError(f'expected inactive production and idle MI50 at 125 W, service: {state}')


def summarize(path):
    log = (path / 'stdout').read_text() + '\n' + (path / 'stderr').read_text()
    phases = cli(log)
    if phases['experts'] != {'resident': 10240, 'total': 10240}:
        raise RuntimeError('expert residency changed')
    kv = re.search(r'Planned INT8 sequence storage: (\d+) logical cells, (\d+) resident cells, '
                   r'(\d+) device bytes, (\d+) pinned host bytes', log)
    if not kv or tuple(map(int, kv.groups())) != EXPECTED_KV:
        raise RuntimeError('KV residency or capacity changed')
    if phases['prompt']['new_tokens'] != 261888 or phases['prompt']['reused_tokens'] != 0:
        raise RuntimeError('not the cold long Prefill path')
    accepted = phases['draft_acceptance']
    if not (accepted['proposed'] > 0 and 0 <= accepted['accepted'] <= accepted['proposed']):
        raise RuntimeError('expected DFlash2 proposals')
    match = re.search(r'^Generated tokens: ([0-9 ]+)$', log, re.M)
    tokens = list(map(int, match[1].split())) if match else []
    if not tokens or len(tokens) != phases['decode']['tokens'] or len(tokens) > 128:
        raise RuntimeError('missing or inconsistent generated IDs')
    ids_path = path / 'generated.ids'
    with ids_path.open('x') as f:
        f.writelines(f'{t}\n' for t in tokens)
    hw = read(path / 'hardware.json')
    temps = [s['edge_millicelsius'] for s in hw]
    energy = sum((b['time_unix_ns'] - a['time_unix_ns']) / 1e9 *
                 (a['power_microwatts'] + b['power_microwatts']) / 2e6 for a, b in zip(hw, hw[1:]))
    result = {**phases, 'planned_kv': dict(zip(('logical_cells', 'resident_cells', 'device_bytes', 'pinned_bytes'), EXPECTED_KV)),
              'prompt_plus_generation_s': phases['prompt']['seconds'] + phases['decode']['seconds'],
              'process': read(path / 'process.json'), 'gpu': {'samples': len(hw), 'edge_start_c': temps[0] / 1000,
                  'edge_peak_c': max(temps) / 1000, 'peak_sampled_vram_bytes': max(x['vram_bytes'] for x in hw),
                  'all_samples_125w': all(x['power_cap_microwatts'] == 125_000_000 for x in hw),
                  'sampled_process_board_joules': energy}, 'generated_ids_sha256': sha256(ids_path)}
    write(path / 'summary.json', result)
    return result, tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate', type=lambda x: Path(x).resolve(strict=True))
    p.add_argument('identity', type=Path, help='candidate source commit, engine tree and executable SHA256 from build')
    p.add_argument('out', type=lambda x: Path(x).resolve())
    p.add_argument('--plan', action='store_true', help='verify inputs without accessing GPU or creating output')
    a = p.parse_args()
    if a.out.exists() or a.out.is_relative_to(REF / 'runs'):
        p.error('output must be a new directory outside independent references')
    check(FINAL, FINAL_SHA)
    control_arm = read(FINAL)
    control = Path(control_arm['executable']).resolve(strict=True)
    check(control, control_arm['executable_sha256'])
    candidate = read(a.identity)
    check(a.candidate, candidate['executable_sha256'])
    if candidate['parent_source'] != CONTROL or candidate['executable_sha256'] == control_arm['executable_sha256']:
        p.error('expected a distinct candidate built from the requested base')
    args = control_arm['argv'][control_arm['argv'].index(str(control)) + 1:]
    args[args.index('--tokens-file') + 1] = str(PROMPT)
    check(PROMPT, PROMPT_SHA)
    ids = PROMPT.read_bytes().split()
    tiles = [tuple(ids[i:i+8192]) for i in range(0, len(ids), 8192)]
    if len(ids) != 261888 or len(set(tiles)) != len(tiles):
        p.error('expected the pinned non-tiled prompt')
    artifacts = dict(control_arm['model_artifacts'])
    del artifacts['--tokens-file']
    for item in artifacts.values():
        st = Path(item['path']).stat()
        if (st.st_size, st.st_mtime_ns) != (item['bytes'], item['mtime_ns']):
            raise RuntimeError(f'archived model artifact metadata changed: {item}')
    check(Path(args[args.index('--pack') + 1]) / 'index.txt', control_arm['pack_index_sha256'])
    check(Path(artifacts['--rocblas-tuning']['path']), control_arm['tuning_sha256'])
    check(Path(artifacts['--draft-vocab']['path']), control_arm['draft_vocab_sha256'])
    check(Path(artifacts['--draft-model']['path']), DRAFT_SHA)
    plan = {'schema_version': 1, 'control': {'source_commit': CONTROL, 'engine_tree': CONTROL_TREE,
                'engine_identical_archived_source': control_arm['source_commit'], 'archive_command_sha256': FINAL_SHA,
                'executable': str(control), 'executable_sha256': control_arm['executable_sha256']},
            'candidate': {**candidate, 'executable': str(a.candidate)}, 'prompt_path': str(PROMPT),
            'prompt_sha256': PROMPT_SHA, 'prompt_tokens': len(ids), 'distinct_aligned_prompt_tiles': len(tiles),
            'model_artifacts': artifacts, 'pack_index_sha256': control_arm['pack_index_sha256'],
            'draft_vocab_sha256': control_arm['draft_vocab_sha256'], 'draft_model_sha256': DRAFT_SHA,
            'tuning_sha256': control_arm['tuning_sha256'], 'args_for_both': args, 'order': ['control', 'candidate'],
            'gpu_bdf': GPU.name, 'cap_watts': 125, 'timeout_each_seconds': 360}
    if a.plan:
        print(json.dumps(plan, indent=2))
        return
    if shutil.disk_usage(a.out.parent).free < 4 * 1024**3:
        p.error('need 4 GiB free in the archive filesystem')
    # Run's finally block signals and waits for the timeout process group before unlocking.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with workstation() as cap:
        idle(cap)
        a.out.mkdir()
        write(a.out / 'plan.json', plan)
        temp = cap.with_name('temp1_input')
        first_temp = int(temp.read_text())
        run(a.out / 'control', control, args, 360, cap)
        c, cids = summarize(a.out / 'control')
        # Start as close to the first arm as practical. Keep one pair even if the card stays warmer.
        cool = time.monotonic()
        while int(temp.read_text()) > first_temp + 3000 and time.monotonic() - cool < 90:
            time.sleep(2)
        idle(cap)
        cooldown_s = time.monotonic() - cool
        run(a.out / 'candidate', a.candidate, args, 360, cap)
        n, nids = summarize(a.out / 'candidate')
        first_change = next((i for i, (x, y) in enumerate(zip(cids, nids)) if x != y), min(len(cids), len(nids)))
        write(a.out / 'comparison.json', {'control': c, 'candidate': n, 'cooldown_s': cooldown_s,
              'identical_ids': cids == nids, 'common_generated_prefix_length': first_change,
              'prompt_s_saved': c['prompt']['seconds'] - n['prompt']['seconds'],
              'prompt_plus_generation_s_saved': c['prompt_plus_generation_s'] - n['prompt_plus_generation_s'],
              'limit': 'One ordered pair, not a repeatability test. Prompt time includes the first Window/draft context; '
                       'decode may follow a different trajectory. No 256K independent FP32 reference or acceptance claim.'})


if __name__ == '__main__':
    main()
