#!/usr/bin/env python3
"""CPU-only Q4_K × Q8_1 arithmetic screen for Workstation layer-0 GDN QKV."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from replay_workstation_precision import sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile

T, N, K = 8192, 8192, 2048
G = K // 32


def decode(blocks):
    """Return the original Q4_K nibbles and affine factors per 32 values."""
    s = blocks[..., 4:16]
    scale = np.concatenate((s[..., :4] & 63, (s[..., 8:] & 15) | ((s[..., :4] >> 6) << 4)), axis=-1)
    minimum = np.concatenate((s[..., 4:8] & 63, (s[..., 8:] >> 4) | ((s[..., 4:8] >> 6) << 4)), axis=-1)
    scale = (blocks[..., :2].copy().view('<f2').astype('f4') * scale).reshape(N, G)
    minimum = (blocks[..., 2:4].copy().view('<f2').astype('f4') * minimum).reshape(N, G)
    q = blocks[..., 16:].reshape(N, K // 256, 4, 32)
    codes = np.stack((q & 15, q >> 4), axis=-2).reshape(N, G, 32)
    return codes, scale, minimum


def encode(x):
    """Match the finite Q8_1 code rule and the FP16 scale/raw-sum storage."""
    amax = np.max(np.abs(x), axis=-1)
    d = np.minimum(amax / np.float32(127), np.float32(65504))
    ratio = np.divide(x, d[..., None], out=np.zeros_like(x), where=d[..., None] != 0)
    ratio = np.clip(ratio, -127, 127).astype('f8')
    code = np.trunc(ratio + np.copysign(0.5, ratio)).astype('i1')  # roundf, not nearest-even
    idx = np.arange(32)
    summed = x
    for step in (16, 8, 4, 2, 1):  # warp_sum uses the same XOR tree.
        summed = summed + summed[..., idx ^ step]
    raw_sum = x.astype('f8').sum(axis=-1)
    return code, d.astype('f2').astype('f8'), raw_sum, summed[..., 0].clip(-65504, 65504).astype('f2').astype('f8')


def tails(values):
    return {key: float(v) for key, v in zip(('median', 'p95', 'p99', 'p999', 'max'),
                                           np.quantile(values, [.5, .95, .99, .999, 1]), strict=True)}


def metrics(ref, got):
    err = got - ref
    row_error = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), np.finfo('f8').tiny)
    return {'relative_l2': float(np.linalg.norm(err) / np.linalg.norm(ref)),
            'mean_signed_error': float(err.mean()), 'abs_error': tails(np.abs(err)), 'row_relative_l2': tails(row_error)}


def fma32(a, b, c):
    return (a.astype('f8') * b.astype('f8') + c).astype('f4')


def arithmetic_sample(xq, dx, sx, wq, sw, mw):
    """Evaluate the proposed cast, multiply and two-FMA schedule before half output."""
    result = np.zeros((xq.shape[0], wq.shape[0]), dtype='f4')
    dx, sx = dx.astype('f4'), sx.astype('f4')
    for g in range(G):
        # FP32 products/sums are exact integers here: 32 × 15 × 127 < 2^24.
        dot = xq[:, g].astype('f4') @ wq[:, g].astype('f4').T
        result = fma32(-sx[:, g, None], mw[None, :, g], result)
        result = fma32(dot, dx[:, g, None] * sw[None, :, g], result)
    return result.astype('f8')


def main(base, gguf):
    def saved(suffix):
        return base.with_name(base.name + suffix)

    f = GGUFFile(gguf)
    tensor, = [q for q in f.tensors if q.name == 'blk.0.attn_qkv.weight']
    if tensor.type_name != 'Q4_K' or tensor.shape != [K, N]:
        raise ValueError('expected original layer-0 GDN QKV Q4_K [2048,8192]')
    meta = json.loads(saved('.json').read_text())
    if tuple(meta[key] for key in ('T', 'N', 'K', 'ldc', 'layer')) != (T, N, K, N, 0):
        raise ValueError('expected layer-0 GDN QKV capture at compact half pitch')
    blob = np.memmap(gguf, 'u1', 'r', offset=f.data_start + tensor.offset, shape=(N, K // 256, 144))
    wq, sw, mw = decode(blob)
    native_w = (wq * sw[..., None] - mw[..., None]).reshape(N, K)
    if not np.array_equal(native_w, np.load(saved('.original.npy'), allow_pickle=False, mmap_mode='r')):
        raise ValueError('raw Q4_K decode differs from the independent saved original-weight image')
    for suffix, count in (('.x.f16', T*K), ('.w.f16', N*K), ('.default-f16o.y', T*N)):
        if saved(suffix).stat().st_size != 2 * count:
            raise ValueError(f'unexpected fixture file length: {suffix}')
    x_all = np.memmap(saved('.x.f16'), '<f2', 'r', shape=(T, K))
    x_group = x_all.astype('f4').reshape(T, G, 32)
    peak = np.max(np.abs(x_group), axis=-1)
    rms = np.sqrt(np.mean(x_group * x_group, axis=-1))
    crest = np.divide(peak, rms, out=np.zeros_like(peak), where=rms != 0)
    row_peak = peak.max(axis=1)
    row_rms = np.sqrt(np.mean(rms * rms, axis=1))
    row_crest = np.divide(row_peak, row_rms, out=np.zeros_like(row_peak), where=row_rms != 0)
    def distinct_extremes(key):
        ids, seen = [], set()
        for row in np.argsort(-key, kind='stable'):
            bits = x_all[row].tobytes()
            if bits not in seen:
                seen.add(bits)
                ids.append(row)
                if len(ids) == 16:
                    break
        return np.asarray(ids, dtype=int)

    uniform = np.linspace(0, T-1, 64, dtype=int)
    peak_rows = distinct_extremes(row_peak)
    crest_rows = distinct_extremes(crest.max(axis=1))
    ids = np.union1d(np.union1d(uniform, peak_rows), crest_rows)
    del x_group
    x = x_all[ids].astype('f4').reshape(-1, G, 32)
    xq, dx, sx_exact, sx_half = encode(x)
    xhat = (xq * dx[..., None]).reshape(-1, K)
    fp16_w = np.memmap(saved('.w.f16'), '<f2', 'r', shape=(N, K))
    ctrl = np.memmap(saved('.default-f16o.y'), '<f2', 'r', shape=(T, N))[ids].astype('f8')
    original = x.reshape(-1, K).astype('f8') @ native_w.astype('f8').T
    half_exact = x.reshape(-1, K).astype('f8') @ fp16_w.astype('f8').T
    quant_sum = xhat @ native_w.astype('f8').T
    dqsum = xq.sum(axis=-1) * dx
    raw_half_sum = quant_sum - (sx_half - dqsum) @ mw.astype('f8').T
    raw_exact_sum = quant_sum - (sx_exact - dqsum) @ mw.astype('f8').T

    # The full FP64 forms above model representation. Check a small fixed
    # submatrix with the explicit integer-dot/FP32-accumulator schedule as well.
    cols = np.linspace(0, N-1, 64, dtype=int)
    aidx = np.linspace(0, len(ids)-1, 8, dtype=int)
    arith = {}
    for name, sums, ref in (('quantized_sum', dqsum, quant_sum), ('raw_half_sum', sx_half, raw_half_sum)):
        y = arithmetic_sample(xq[aidx], dx[aidx], sums[aidx], wq[cols], sw[cols], mw[cols])
        exact = ref[np.ix_(aidx, cols)]
        arith[name] = {'before_half_rounding_vs_fp64': metrics(exact, y),
                       'half_outputs_changed_by_simulated_fp32_schedule': int((y.astype('f2') != exact.astype('f2')).sum())}
    forms = {'f32_accum_half_output_control': ctrl, 'prepared_half_weights_fp64': half_exact,
             'q8_1_quantized_sum': quant_sum.astype('f2').astype('f8'),
             'q8_1_raw_half_sum': raw_half_sum.astype('f2').astype('f8'),
             'q8_1_raw_exact_sum': raw_exact_sum.astype('f2').astype('f8')}
    cohorts = {'uniform': uniform, 'peak': peak_rows, 'crest': crest_rows, 'union': ids}
    score, distinct_activations = {}, {}
    for label, cohort in cohorts.items():
        idx = np.searchsorted(ids, cohort)
        distinct_activations[label] = len(np.unique(x[idx].reshape(-1, K), axis=0))
        score[label] = {mode: {'vs_original_fp64': metrics(original[idx], got[idx]),
                               'vs_f32_accum_half_output': metrics(ctrl[idx], got[idx])}
                        for mode, got in forms.items()}
    path_keys = ('.json', '.x.f16', '.w.f16', '.original.npy', '.default-f16o.y')
    return {'schema_version': 1, 'fixture': str(base), 'fixture_meta': meta,
            'fixture_sha256': {s: sha256(saved(s)) for s in path_keys},
            'trunk': {'path': str(gguf), 'bytes': gguf.stat().st_size, 'tensor': tensor.name,
                      'data_offset_bytes': f.data_start + tensor.offset, 'tensor_bytes': blob.nbytes,
                      'tensor_sha256': hashlib.sha256(blob).hexdigest(), 'encoding': tensor.type_name,
                      'all_qkv_encodings': dict(Counter(q.type_name for q in f.tensors if q.name.endswith('.attn_qkv.weight')))},
            'numpy': np.__version__, 'rows': {name: cohort.tolist() for name, cohort in cohorts.items()},
            'distinct_activation_rows': distinct_activations,
            'all_activation_groups': {'count': T*G, 'zero_groups': int((peak == 0).sum()),
                                      'nonfinite_values': int((~np.isfinite(x_all)).sum()),
                                      'group_absmax': tails(peak), 'group_absmax_over_rms': tails(crest),
                                      'row_absmax_over_rms': tails(row_crest),
                                      'rows_peak_above_6_row_rms': int((row_crest > 6).sum())},
            'fp64_signals': {'original_native_weights': 'original Q4_K affine decode × saved half activation',
                             'q8_1_quantized_sum': 'native Q4_K offset × dx * sum(xq); existing Q4_K MMVQ correction',
                             'q8_1_raw_half_sum': 'native Q4_K offset × FP16(sum(original x)); Q8_1 stored raw-sum correction',
                             'q8_1_raw_exact_sum': 'native Q4_K offset × exact sum(original x); not a storage proposal'},
            'scores': score, 'arithmetic_sample': {'token_rows': ids[aidx].tolist(), 'output_columns': cols.tolist(),
                                                  'policies': arith},
            'limits': ['CPU-only representation and arithmetic replay, not HIP parity or performance.',
                       'One real layer-0 Q4_K capture and historic half-output FP32-accumulator replay; the latter is not the captured FP16-accumulator y.',
                       'Cohorts intentionally overlap. Peak and crest select the 16 highest distinct activation rows by row absmax and max group crest respectively; these are stress samples, not incidence estimates. Scores include all 8192 outputs for each sampled row.']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixture', type=Path)
    p.add_argument('trunk', type=Path)
    args = p.parse_args()
    print(json.dumps(main(args.fixture, args.trunk), indent=2, allow_nan=False))
