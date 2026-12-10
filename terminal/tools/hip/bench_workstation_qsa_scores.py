#!/usr/bin/env python3
"""Measure one synthetic 256K Prefill scorer case on the idle Workstation MI50."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from run_workstation_perf import GPU, sample, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('source_commit')
    p.add_argument('out', type=Path)
    p.add_argument('--probe', action='store_true', help='compare FP16 packing and prefetch variants against the inline scorer')
    p.add_argument('--plan', action='store_true', help='resolve command and identity without accessing the GPU')
    a = p.parse_args()
    binary = a.binary.resolve(strict=True)
    env = {'HOME': os.environ['HOME'], 'PATH': os.environ['PATH'], 'LC_ALL': 'C', 'QSA_BENCH_HASH': '1'}
    if a.probe:
        env['QSA_BENCH_PACK_PROBE'] = '1'
    argv = ['timeout', '--kill-after=2s', '12s', 'numactl', '--cpunodebind=0', '--membind=0',
            str(binary), '262144', '256', '6', '262144']
    record = {'argv': argv, 'env': env, 'executable_sha256': sha256(binary), 'source_commit': a.source_commit,
              'gpu_bdf': GPU.name, 'required_power_cap_w': 125, 'input': 'std::mt19937 seed 7, synthetic'}
    if a.plan:
        print(json.dumps(record, indent=2))
        return 0

    hw, = GPU.glob('hwmon/hwmon*')
    sensors = {'power_cap_uw': hw / 'power1_cap', 'power_uw': hw / 'power1_input',
               'sclk_hz': hw / 'freq1_input', 'mclk_hz': hw / 'freq2_input',
               'temp_millic': hw / 'temp1_input', 'vram_bytes': GPU / 'mem_info_vram_used',
               'busy_pct': GPU / 'gpu_busy_percent'}
    with open('/tmp/mi50.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = subprocess.check_output(['systemctl', 'show', 'strata.service', '-p', 'ActiveState', '--value'],
                                        text=True).strip()
        initial = sample(sensors)
        if (state != 'inactive' or initial['power_cap_uw'] != 125_000_000 or initial['busy_pct'] != 0
                or initial['vram_bytes'] is None or initial['vram_bytes'] >= 100_000_000):
            p.error(f'expected inactive strata.service and idle MI50 at 125 W: {state}, {initial}')
        a.out.mkdir()
        (a.out / 'run.json').write_text(json.dumps({**record, 'initial': initial}, indent=2) + '\n')
        start = time.monotonic()
        cap_ok = True
        with (a.out / 'bench.log').open('wb') as log, (a.out / 'gpu.jsonl').open('w', buffering=1) as gpu:
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                while proc.poll() is None:
                    row = sample(sensors)
                    cap_ok &= row['power_cap_uw'] == 125_000_000
                    gpu.write(json.dumps(row) + '\n')
                    time.sleep(.05)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                status = proc.wait()
        result = {'exit_code': status, 'cap_ok': cap_ok, 'wall_s': time.monotonic() - start}
        (a.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print((a.out / 'bench.log').read_text())
    return status or int(not cap_ok)


if __name__ == '__main__':
    raise SystemExit(main())
