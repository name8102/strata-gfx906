#!/usr/bin/env python3
"""CPU-only screen of Workstation Prefill index scores; no synthetic key extension."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


QUANTILES = [0, .01, .1, .5, .9, .99, 1]
HALF = 2**-15  # FP32 dot2/scale/head accumulation allowance (see quantized()).


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def quantiles(values):
    return np.quantile(values, QUANTILES).tolist()


def relative(ref, got):
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def half(x):
    return np.clip(x, -65504, 65504).astype('f2').astype('f8')


def rank(score):
    return np.argsort(-score, kind='stable')


def pick(score, cells, width):
    full, tail = divmod(cells, 4)
    whole, partial = divmod(width - tail, 4)
    order = rank(score)
    ids = (4 * order[:whole, None] + np.arange(4)).ravel()
    extra = 4 * order[whole] + np.arange(partial) if partial else []
    return np.sort(np.concatenate((ids, np.arange(4 * full, cells), extra)).astype('i4'))


def encode(x, group):
    x = x.reshape(*x.shape[:-1], -1, group)
    scale = (np.abs(x).max(axis=-1) / 127).astype('f4').astype('f8')
    code = np.rint(x / np.where(scale > 0, scale, 1)[..., None]).clip(-127, 127).astype('i1')
    rounded = code * scale[..., None]
    return code, scale, *(np.linalg.norm(y, axis=-1) for y in (x, rounded, x - rounded))


def quantized(q, k):
    qi, qs, qn, q8n, qe = q
    ki, ks, kn, k8n, ke = k
    # Signed products accumulate in int32; worst case 128*127*127. Every
    # q-head/key/group has its own scale. Restore them BEFORE head ReLU.
    packed_dot = np.einsum('hgd,bgd->hbg', qi.astype('i4'), ki.astype('i4'), dtype='i4')
    scaled = packed_dot.astype('f4') * (qs[:, None] * ks[None]).astype('f4')
    dot = np.add.accumulate(scaled, axis=-1)[..., -1]
    score = np.add.accumulate(np.maximum(dot, 0), axis=0)[-1].astype('f8')
    # Both expansions of q.k - q8.k8 give a separable Cauchy bound. With
    # ordinary FP32 rounding (no overflow), 2^-15 covers <=256 FP32 steps
    # at u=2^-24 for the reference, plus screen rounding and head sums.
    outer = lambda a, b: a[:, None] * b[None]
    eps = (np.minimum(outer(qe, kn) + outer(q8n, ke), outer(qn, ke) + outer(qe, k8n))
           + HALF * (outer(qn, kn) + outer(q8n, k8n))).sum(axis=-1)
    return score, dot, eps


def screen(lower, upper, edges):
    band = np.zeros(len(lower), bool)
    contenders = np.zeros_like(band)
    cutoffs = []
    for n in edges:
        # The nth order statistic is monotone in every element. Strict
        # rejection is required; ties must still reach the exact selector.
        lo = np.partition(lower, -n)[-n]
        hi = np.partition(upper, -n)[-n]
        band |= (upper >= lo) & (lower <= hi)
        contenders |= upper >= lo
        cutoffs.append([float(lo), float(hi)])
    return band, contenders, cutoffs


def correct(approx, control, band):
    # Use captured exact scores only to model correction. A device kernel
    # must reproduce fdot2 accumulation order for corrected pairs.
    return np.where(band, control, approx)


def replay(path):
    files = set()

    def load(name, dtype, *shape):
        file = path / name
        files.add(file)
        return np.fromfile(file, dtype).reshape(shape)

    meta_file = path / 'fixture.json'
    meta = json.loads(meta_file.read_text())
    files.add(meta_file)
    cells, first, heads, kv_heads, dim, ih, idim, block, page, width = (
        meta[n] for n in ('cells', 'first_query', 'query_heads', 'kv_heads', 'head_dim',
                          'index_heads', 'index_dim', 'block', 'page', 'cap'))
    if (ih, idim, block, width) != (4, 128, 4, 2051) or first < width or first >= cells:
        raise ValueError('expected a sparse Workstation QSA fixture')
    nq = cells - first
    query = half(load('index-q.f32', '<f4', nq, ih, idim))
    keys = half(load('index-k.f32', '<f4', cells // block, idim))
    if not (np.isfinite(query).all() and np.isfinite(keys).all()):
        raise ValueError('nonfinite scorer operand')
    selected = load('selected.i32', '<i4', nq, width)
    attention_path = path / 'attention.f32'
    if attention_path.is_file():
        observed = load('attention.f32', '<f4', nq, heads, dim)
        q_attn = load('q.f32', '<f4', nq, heads, dim).astype('f8')
        table = load('pages.i32', '<i4', cells // page)

        def decode(name):
            shape = (len(table), kv_heads, page, dim // 64)
            codes = load(name + '.i8', 'i1', *shape, 64)
            scales = load(name + '-scale.f16', '<f2', *shape)
            return (codes[table] * scales[table][..., None].astype('f8')).transpose(0, 2, 1, 3, 4).reshape(cells, kv_heads, dim)

        kk, vv = decode('k'), decode('v')
        kv_ids = np.arange(heads) // (heads // kv_heads)

        def attend(i, ids):
            logits = np.einsum('hd,shd->hs', q_attn[i], kk[ids][:, kv_ids]) / np.sqrt(dim)
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            return np.einsum('hs,shd->hd', p / p.sum(axis=1, keepdims=True), vv[ids][:, kv_ids])

    encoded = {g: (encode(query, g), encode(keys, g)) for g in (128, 32)}
    rows = []
    panels = {}
    for i, pos in enumerate(range(first, cells)):
        visible, tail = divmod(pos + 1, 4)
        whole, partial = divmod(width - tail, 4)
        edges = [whole, whole + 1] if partial else [whole]
        gpu = load(f'score-{pos}.f32', '<f4', visible).astype('f8')
        if not np.isfinite(gpu).all() or not np.array_equal(pick(gpu, pos + 1, width), selected[i]):
            raise ValueError(f'archived scores do not reproduce the selected cells at {pos}')
        order = rank(gpu)
        ref = np.maximum(query[i] @ keys[:visible].T, 0).sum(axis=0)
        detail = {'position': pos, 'complete_blocks': visible, 'partial_selected_cells': partial,
                  'score_quantiles': quantiles(gpu), 'zero_scores': int(np.count_nonzero(gpu == 0)),
                  'fp64_half_vs_gpu_max_abs': float(np.max(np.abs(ref - gpu))),
                  'fp64_half_cell_misses': int(width - np.intersect1d(pick(ref, pos + 1, width), selected[i]).size),
                  'boundaries': [{'rank': j, 'score': gpu[order[j-1]], 'margin': gpu[order[j-1]] - gpu[order[j]],
                                  'counts_within': {str(w): int((np.abs(gpu - gpu[order[j-1]]) <= w).sum())
                                                    for w in (.001, .01, .025, .05, .1, .25, .5)}} for j in edges],
                  'modes': {}}
        ref_attn = attend(i, selected[i]) if attention_path.is_file() else None
        if ref_attn is not None:
            detail['attention_fp64_decoded_kv_vs_capture_rel_rms'] = relative(ref_attn, observed[i])

        def report(label, value, score, band):
            ids = pick(score, pos + 1, width)
            detail['modes'][label] = {
                'wrong_cells': int(width - np.intersect1d(ids, selected[i]).size), **value}
            if ref_attn is not None:
                detail['modes'][label]['attention_selection_only_rel_rms'] = relative(ref_attn, attend(i, ids))
            if band is not None:
                panels.setdefault(label, set()).update((pos // 8, int(b) // 128) for b in np.flatnonzero(band))

        for group, (q_enc, k_enc) in encoded.items():
            approx, dots, eps_head = quantized(tuple(x[i] for x in q_enc), tuple(x[:visible] for x in k_enc))
            report(f'i8-{group}-direct', {'max_abs': float(np.max(np.abs(approx - gpu))),
                                          'relative_rms': relative(gpu, approx)}, approx, None)
            # ReLU is monotone; use it to tighten score intervals, especially
            # for heads whose upper bound is still non-positive.
            modes = {'per_key': (np.minimum(approx, np.maximum(dots - eps_head, 0).sum(0)),
                                 np.maximum(approx, np.maximum(dots + eps_head, 0).sum(0)))}
            uniform = eps_head.sum(axis=0).max()
            modes['uniform'] = approx - uniform, approx + uniform
            if group == 128:
                # Fixed, deliberately uncertified ablations; never fit a band
                # to the archive's maximum error and call it a guarantee.
                modes.update({f'fixed_{e}': (approx - e, approx + e) for e in (.025, .05, .1, .25)})
            for label, (lo, hi) in modes.items():
                lo, hi = np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)
                band, cand, cuts = screen(lo, hi, edges)
                failures = int(((gpu < lo) | (gpu > hi)).sum())
                excluded = int((~cand[order[:max(edges)]]).sum())
                rescored = correct(approx, gpu, band)
                if label in ('per_key', 'uniform') and (failures or excluded or not np.array_equal(
                        pick(rescored, pos + 1, width), selected[i])):
                    raise ValueError(f'certified screen failed at {pos} ({group}, {label})')
                report(f'i8-{group}-{label}', {'cutoffs': cuts, 'interval_escapes': failures,
                                              'top_boundary_blocks_falsely_excluded': excluded,
                                              'candidates': int(cand.sum()), 'rescored_pairs': int(band.sum()),
                                              'interval_width_quantiles': quantiles(hi - lo)}, rescored, band)
        rows.append(detail)
    total_panels = len({(p // 8, b) for p in range(first, cells) for b in range(((p + 1) // 4 + 127) // 128)})
    return {'fixture': meta, 'fixture_path': str(path), 'sha256': {f.name: digest(f) for f in sorted(files)},
            'rows': rows, 'correction_tile_shape_queries_x_keys': [8, 128],
            'correction_tiles': {k: len(v) for k, v in panels.items()}, 'all_tiles': total_panels}


def reference_8k(run):
    """Independent whole-block scores, not a same-operand Strata replay."""
    chunk = run / '8192'
    files = [run / 'manifest.json', chunk / 'qsa_positions.npy']
    positions = np.load(files[-1], allow_pickle=False).tolist()
    layers = {}
    for layer in range(3, 40, 4):
        scores_file = chunk / f'indexer_score-{layer}.npy'
        top_file = chunk / f'indexer_top_k-{layer}.npy'
        files.extend((scores_file, top_file))
        top = np.load(top_file, allow_pickle=False)
        rows = []
        for i, (p, scores) in enumerate(zip(positions, np.load(scores_file, allow_pickle=False), strict=True)):
            visible = (p + 1) // 4
            scores = scores[np.isfinite(scores)]
            width = len(top[i])
            if len(scores) != visible or not 0 < width < visible:
                raise ValueError(f'invalid compressed score row {run.name}/{layer}/{p}')
            chosen = rank(scores)
            cutoff = float(scores[chosen[width - 1]])
            rows.append([cutoff, cutoff - float(scores[chosen[width]]), int((np.abs(scores - cutoff) <= .01).sum()),
                         int(width - np.intersect1d(chosen[:width], top[i]).size), *quantiles(scores)])
        layers[str(layer)] = rows
    return {'archive': str(run), 'sha256': {f.name: digest(f) for f in files}, 'positions': positions,
            'columns': ['cutoff', 'margin', 'blocks_within_0.01', 'different_blocks', *QUANTILES], 'layers': layers}


def historical(base_dir):
    """Old FP16-vs-FP32 full runs yield actual cells, not score magnitudes."""
    files = [base_dir / f'probe-{mode}.qsa' for mode in ('base', 'fp32')]
    logs = [base_dir / f'probe-{mode}.log' for mode in ('base', 'fp32')]
    logit = base_dir / 'probe-fp32-comparison.json'
    records = []
    with files[0].open('rb') as a, files[1].open('rb') as b:
        while (header := np.fromfile(a, '<i4', 4)).size:
            if not np.array_equal(header, np.fromfile(b, '<i4', 4)):
                raise ValueError('historical selection archives are not aligned')
            layer, first, rows, width = map(int, header)
            if not (0 <= layer < 10 and first >= 0 and 0 < rows <= 8192 and width == 2051):
                raise ValueError(f'unsupported selection header: {header}')
            data = [np.fromfile(f, '<i4', rows * width).reshape(rows, width) for f in (a, b)]
            sample = range(0, rows, 128)
            records.append({'qsa_layer_ordinal': layer, 'first': first, 'rows_in_archive': rows,
                            'sample_positions': [first + i for i in sample],
                            'changed_cells': [width - int(np.intersect1d(data[0][i], data[1][i], assume_unique=True).size)
                                              for i in sample]})
        if b.read(1):
            raise ValueError('extra records in FP32 archive')
    return {'archive': str(base_dir), 'sha256': {f.name: digest(f) for f in files + logs + [logit, base_dir / 'probe-262144.tokens']},
            'records': records, 'full_run_logit_comparison': json.loads(logit.read_text()),
            'limit': 'Independent historical model runs; feedback changes operands. No index scores or INT8 logits.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixture', type=Path)
    p.add_argument('--historical', type=Path, help='directory with the old 262K FP16/FP32 probe archives')
    p.add_argument('--reference-8k', type=Path, nargs='+', help='independent reference run directories')
    args = p.parse_args()
    results = {'schema_version': 1, 'quantiles': QUANTILES, 'numpy': np.__version__, 'same_input': replay(args.fixture)}
    if args.reference_8k:
        results['reference_8k'] = [reference_8k(run) for run in args.reference_8k]
    if args.historical:
        results['historical'] = historical(args.historical)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
