#!/usr/bin/env python3
"""Use FP64 to separate representation from arithmetic in real Workstation fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np

from score_workstation_logits import sha256


def read(root, file, dtype, shape):
    path = root / file
    return np.fromfile(path, dtype).reshape(shape)


def error(ref, got):
    d = got - ref
    return {'relative_rms': float(np.linalg.norm(d) / np.linalg.norm(ref)) if np.any(ref) else None,
            'rms': float(np.sqrt(np.mean(d * d))), 'max_abs': float(np.max(np.abs(d))),
            'mean_error': float(np.mean(d))}


def gemm(base, sample, original_weight=None):
    def path(suffix):
        return base.with_name(base.name + suffix)

    meta = json.loads(path('.json').read_text())
    t, n, k = [meta[name] for name in ('T', 'N', 'K')]
    if sample < 1:
        raise ValueError('sample must be positive')
    rows = np.linspace(0, t - 1, min(t, sample), dtype=int)
    x = np.memmap(path('.x.f16'), '<f2', 'r', shape=(t, k))[rows].astype('f8')
    w = np.fromfile(path('.w.f16'), '<f2').reshape(n, k).astype('f8')
    exact = x @ w.T
    rounded = exact.astype('f2').astype('f8')
    captured = np.memmap(path('.y'), '<f2' if meta['output'] == 'f16' else '<f4', 'r', shape=(t, n))
    results = {}
    for y_file in sorted(base.parent.glob(base.name + '.*.time')):
        mode, ms, unit = y_file.read_text().split()
        if unit != 'ms':
            raise ValueError(f'{y_file}: expected milliseconds')
        dtype = '<f4' if mode == 'default-f32-out' else '<f2'
        output_path = path('.' + mode + '.y')
        y = np.memmap(output_path, dtype, 'r', shape=(t, n))[rows].astype('f8')
        results[mode] = {'ms': float(ms), 'sha256': sha256(output_path),
                         'vs_exact_half_operands': error(exact, y),
                         'vs_correctly_rounded_output': error(exact.astype(dtype).astype('f8'), y)}
    out = {'fixture': meta, 'sample_token_rows': rows.tolist(), 'captured_vs_exact_half_operands': error(exact, captured[rows]),
           'half_output_rounding_only': error(exact, rounded), 'replays': results,
           'input_sha256': {s: sha256(path(s)) for s in ('.x.f16', '.w.f16', '.y')}}
    if original_weight is not None:
        full = np.load(original_weight, allow_pickle=False).astype('f8')
        if full.shape != w.shape:
            raise ValueError('original weight shape differs from the fixture')
        baseline = x @ full.T
        out['original_weight'] = {'sha256': sha256(original_weight), 'values': error(full, w),
                                  'product_given_actual_half_activation': error(baseline, exact),
                                  'direct_fp16_values': error(full, full.astype('f2').astype('f8'))}
    return out


def qsa(path, reference_chunk=None, reference_layer=None):
    meta = json.loads((path / 'fixture.json').read_text())
    cells, first, qh, kh, d, ih, idim, block, page, cap, budget = (meta[k] for k in (
        'cells', 'first_query', 'query_heads', 'kv_heads', 'head_dim', 'index_heads', 'index_dim',
        'block', 'page', 'cap', 'top_k_cells'))
    nq = cells - first
    iq = read(path, 'index-q.f32', '<f4', (nq, ih, idim)).astype('f8')
    ik = read(path, 'index-k.f32', '<f4', (cells // block, idim)).astype('f8')
    q = read(path, 'q.f32', '<f4', (nq, qh, d)).astype('f8')
    k = read(path, 'k.f32', '<f4', (cells, kh, d)).astype('f8')
    v = read(path, 'v.' + meta['v_dtype'], '<f2' if meta['v_dtype'] == 'f16' else '<f4', (cells, kh, d)).astype('f8')
    observed = read(path, 'attention.f32', '<f4', (nq, qh, d)).astype('f8')
    ids = read(path, 'selected.i32', '<i4', (nq, cap))
    table = read(path, 'pages.i32', '<i4', (cells // page,))

    def decoded(prefix):
        code = read(path, prefix + '.i8', 'i1', (len(table), kh, page, d // 64, 64))
        scale = read(path, prefix + '-scale.f16', '<f2', (len(table), kh, page, d // 64))
        pairs = code[table].astype('f8') * scale[table][..., None]
        return pairs.transpose(0, 2, 1, 3, 4).reshape(cells, kh, d)

    k8, v8 = decoded('k'), decoded('v')
    heads = np.arange(qh) // (qh // kh)
    ideal, represented, v_only, k_only, changed_selection, whole_blocks_only = ([] for _ in range(6))
    score_ideal, score_quant, probs_ideal, probs_quant, fixed_k, fixed_k8, fixed_v, fixed_v8 = ([] for _ in range(8))
    scores = []
    # Reference archive stores compressed IDs. Compare only positions present in
    # both archives; this is not a same-input measurement.
    reference_selection = {}
    if reference_chunk is not None:
        if reference_layer is None:
            raise ValueError('specify the layer shared by the fixture and the independent archive')
        for pos, selected in zip(np.load(reference_chunk / 'qsa_positions.npy').reshape(-1),
                                 np.load(reference_chunk / f'indexer_top_k-{reference_layer}.npy'), strict=True):
            reference_selection[int(pos)] = selected
    for i, pos in enumerate(range(first, cells)):
        complete, tail = divmod(pos + 1, block)
        width = min(pos + 1, budget + block - 1)
        # The kernel's budget is in cells. After the forced live tail it can
        # also select a prefix of the next ranked complete block.
        kept, partial = divmod(width - tail, block)
        cells_i = ids[i, :width]
        if len(np.unique(cells_i)) != width or np.min(cells_i) < 0 or np.max(cells_i) > pos:
            raise ValueError(f'invalid selected cells at {pos}')
        got_blocks = np.flatnonzero(np.bincount(cells_i // block) == block)

        def pick(rank):
            parts = [(rank[:kept, None] * block + np.arange(block)).ravel(), np.arange(complete * block, pos+1)]
            if partial:
                parts.append(rank[kept] * block + np.arange(partial))
            return np.sort(np.concatenate(parts))
        gpu = read(path, f'score-{pos}.f32', '<f4', (complete,)).astype('f8')
        keys = ik[:complete]
        query = iq[i]
        exact = np.maximum(query @ keys.T, 0).sum(axis=0)
        half = np.maximum(query.astype('f2').astype('f8') @ keys.astype('f2').astype('f8').T, 0).sum(axis=0)
        rank = np.argsort(-exact, kind='stable')
        gpu_rank = np.argsort(-gpu, kind='stable')
        if not np.array_equal(pick(gpu_rank), np.sort(cells_i)):
            raise ValueError(f'GPU scorer and selector disagree at {pos}')
        alt = pick(rank)
        worst = float(np.max(np.abs(exact - gpu)))
        edges = [j for j in (kept, kept + 1 if partial else 0) if 0 < j < complete]
        boundary = np.zeros(complete, dtype=bool)
        for j in edges:
            boundary |= np.abs(gpu - gpu[gpu_rank[j-1]]) <= 2 * worst
        scores.append({'position': pos, 'complete_blocks': complete, 'selected_whole_blocks': kept,
                       'selected_cells_from_partial_rank': partial,
                       'boundary_margins': [float(exact[rank[j-1]] - exact[rank[j]]) for j in edges],
                       'boundary_pool_using_sample_max_error': int(boundary.sum()),
                       'gpu_vs_fp64': error(exact, gpu), 'half_operands_only': error(exact, half),
                       'gpu_vs_exact_half_operands': error(half, gpu),
                       'gpu_wrong_whole_blocks': int(kept - np.intersect1d(rank[:kept], got_blocks).size),
                       'gpu_wrong_cells': int(width - np.intersect1d(alt, cells_i).size)})
        if pos in reference_selection:
            scores[-1]['different_from_independent_model_blocks'] = int(
                kept - np.intersect1d(reference_selection[pos], got_blocks).size)

        def select(values, cells):
            return values[cells][:, heads].transpose(1, 0, 2)

        def distribution(keys):
            score = np.einsum('hd,hsd->hs', q[i], keys) / np.sqrt(d)
            p = np.exp(score - score.max(axis=1, keepdims=True))
            return score, p / p.sum(axis=1, keepdims=True)

        def attend(p, values):
            return np.einsum('hs,hsd->hd', p, values)

        ko, vo, kr, vr = [select(a, cells_i) for a in (k, v, k8, v8)]
        fixed_k.append(ko); fixed_k8.append(kr); fixed_v.append(vo); fixed_v8.append(vr)
        so, po = distribution(ko)
        sr, pr = distribution(kr)
        score_ideal.append(so); score_quant.append(sr); probs_ideal.append(po); probs_quant.append(pr)
        ideal.append(attend(po, vo)); represented.append(attend(pr, vr))
        k_only.append(attend(pr, vo)); v_only.append(attend(po, vr))
        _, pa = distribution(select(k8, alt))
        changed_selection.append(attend(pa, select(v8, alt)))
        whole = cells_i[np.isin(cells_i // block, got_blocks) | (cells_i >= complete * block)]
        _, pw = distribution(select(k8, whole))
        whole_blocks_only.append(attend(pw, select(v8, whole)))
    # Different tail lengths make these lists ragged along the selected-cell axis.
    flatten = lambda xs: np.concatenate([x.ravel() for x in xs])
    ideal, represented = np.stack(ideal), np.stack(represented)
    return {'fixture': meta, 'scorer': scores,
            'all_cells': {'k_encode_decode': error(k, k8), 'v_encode_decode': error(v, v8)},
            'fixed_selection': {
                'k_encode_decode': error(flatten(fixed_k), flatten(fixed_k8)),
                'v_encode_decode': error(flatten(fixed_v), flatten(fixed_v8)),
                'score_change_from_k_encoding': error(flatten(score_ideal), flatten(score_quant)),
                'softmax_change_from_k_encoding': error(flatten(probs_ideal), flatten(probs_quant)),
                'output_k_encoding_only': error(ideal, k_only), 'output_v_encoding_only': error(ideal, v_only),
                'output_kv_encoding': error(ideal, represented),
                'output_gpu_vs_fp64_given_decoded_kv': error(represented, observed),
                'output_gpu_vs_unencoded_fp64': error(ideal, observed)},
            'output_effect_of_selection_only_given_decoded_kv': error(represented, changed_selection),
            'output_effect_of_dropping_extra_partial_block': error(represented, whole_blocks_only),
            'fixture_sha256': {f.name: sha256(f) for f in sorted(path.iterdir())}}


def gdn_inputs(chunk, layer):
    q, k, v, state = [np.load(chunk / f'gdn_{name}.npy', allow_pickle=False) for name in ('q', 'k', 'v', 'initial')]
    gate, beta = [np.load(chunk / f'gdn_{name}-{layer}.npy', allow_pickle=False).reshape(v.shape[:2])
                  for name in ('gate', 'beta')]
    return q, k, v, gate, beta, state


def pack_gdn(chunk, layer, output):
    q, k, v, gate, beta, state = gdn_inputs(chunk, layer)
    output.mkdir()
    qkv = np.concatenate([a.reshape(len(q), -1) for a in (q, k, v)], axis=1)
    for name, a in [('qkv', qkv), ('gate', gate), ('beta', beta), ('state', state.transpose(2, 0, 1))]:
        a.astype('<f4').tofile(output / f'{name}.f32')
    return {'tokens': len(q)}


def gdn(chunk, layer, gpu):
    q, k, v, gate, beta, initial = (a.astype('f8') for a in gdn_inputs(chunk, layer))
    tokens, heads, d = v.shape
    observed = read(gpu, 'output.f32', '<f4', (tokens, heads, d)).astype('f8')
    pairing = np.arange(heads) % q.shape[1]
    q, k = q[:, pairing], k[:, pairing]

    def recur(st, start, stop):
        st = st.copy()
        y = []
        for i in range(start, stop):
            st *= np.exp(gate[i])[:, None, None]
            delta = (v[i] - (st @ k[i, ..., None])[..., 0]) * beta[i, :, None]
            st += delta[..., None] * k[i, :, None, :]
            y.append((st @ q[i, ..., None])[..., 0] / np.sqrt(d))
        return np.stack(y), st

    blocks = []
    ref_st, prev_gpu_st, prev = initial, initial, 0
    for stop in sorted({t for t in (16, 32, tokens) if t <= tokens}):
        observed_st = read(gpu, f'state-{stop}.f32', '<f4', (d, heads, d)).transpose(1, 2, 0).astype('f8')
        ref_y, next_st = recur(ref_st, prev, stop)
        same_start_y, same_start_st = recur(prev_gpu_st, prev, stop)
        k_block = k[prev:stop].transpose(1, 0, 2)
        q_block = q[prev:stop].transpose(1, 0, 2)
        kh, qh = (a.astype('f2').astype('f8') for a in (k_block, q_block))
        kk = k_block @ k_block.transpose(0, 2, 1)
        kk_half = kh @ kh.transpose(0, 2, 1)
        prefix = np.cumsum(gate[prev:stop].T, axis=1)
        decay = np.exp(np.tril(prefix[..., None] - prefix[:, None, :]))
        beta_block = beta[prev:stop].T[..., None]
        one = np.eye(stop - prev)
        tri = one + np.tril(beta_block * decay * kk, -1)
        tri_half = one + np.tril(beta_block * decay * kk_half, -1)
        rhs = beta_block * (v[prev:stop].transpose(1, 0, 2) - np.exp(prefix)[..., None] * (k_block @ ref_st.transpose(0, 2, 1)))
        delta = np.linalg.solve(tri, rhs)
        # CPU sensitivity check, not an observation of GPU temporaries.
        delta_represented = (np.linalg.inv(tri_half).astype('f2').astype('f8') @ rhs.astype('f2').astype('f8')).astype('f2').astype('f8')
        previous_error = np.linalg.norm(prev_gpu_st - ref_st)
        blocks.append({'range': [prev, stop], 'output': error(ref_y, observed[prev:stop]),
                       'state': error(next_st, observed_st), 'output_given_gpu_start': error(same_start_y, observed[prev:stop]),
                       'state_given_gpu_start': error(same_start_st, observed_st),
                       'inherited_state_gain': float(np.linalg.norm(same_start_st - next_st) / previous_error) if previous_error else None,
                       'gram_k_k_half_operands': error(np.tril(kk), np.tril(kk_half)),
                       'gram_q_k_half_operands': error(np.tril(q_block @ k_block.transpose(0, 2, 1)), np.tril(qh @ kh.transpose(0, 2, 1))),
                       'triangular_condition_peak': float(np.linalg.cond(tri).max()),
                       'modeled_delta': error(delta, delta_represented),
                       'modeled_solve_residual': error(rhs, tri @ delta_represented)})
        ref_st, prev_gpu_st, prev = next_st, observed_st, stop
    return {'fixture': str(chunk), 'layer': layer, 'tokens': tokens, 'heads': heads,
            'initial_state_norm': float(np.linalg.norm(initial)), 'gate_quantiles': np.percentile(gate, [0, 5, 50, 95, 100]).tolist(),
            'beta_quantiles': np.percentile(beta, [0, 5, 50, 95, 100]).tolist(),
            'gpu_outputs_sha256': {f.name: sha256(f) for f in sorted(gpu.iterdir())}, 'blocks': blocks}


def bf16(bits):
    return (bits.astype('<u4') << 16).view('<f4').astype('f8')


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def quantize(x, group, levels, half_scale=False):
    blocks = x.reshape(*x.shape[:-1], -1, group)
    scale = np.max(np.abs(blocks), axis=-1, keepdims=True) / levels
    z = blocks / np.where(scale > 0, scale, 1.)
    codes = np.copysign(np.floor(np.abs(z) + .5), z)
    if half_scale:
        scale = scale.astype('<f2').astype('f8')
    return (scale * codes).reshape(x.shape)


def packed_weights(pack, names):
    names = set(names)
    out = {}
    with (pack / 'index.txt').open() as index, (pack / 'dense.bin').open('rb') as data:
        for line in index:
            fields = line.split()
            if not fields or fields[0] not in names:
                continue
            file, kind, offset, size, _, _, width, rows = map(int, fields[1:9])
            if file != 0 or kind not in (2, 4):
                raise ValueError('expected Workstation F32/BF16 dense fixture weights')
            data.seek(offset)
            buf = data.read(size)
            a = bf16(np.frombuffer(buf, '<u2')) if kind == 4 else np.frombuffer(buf, '<f4').astype('f8')
            out[fields[0]] = a.reshape(rows, width) if rows else a.reshape(width)
    if set(out) != names:
        raise ValueError('required weights missing from dense pack')
    return out


def moe(path, trunk, pack, reference=None):
    from gguf import GGUFReader, dequantize

    meta = json.loads((path / 'fixture.json').read_text())
    t, k, d, f, ne, nstream, rank, eps = (meta[n] for n in ('rows', 'routes', 'input', 'hidden', 'experts', 'streams', 'hc_rank', 'eps'))
    prefix = f'blk.{meta["layer"]}.'
    wdict = {w.name.removeprefix(prefix): w for w in GGUFReader(trunk).tensors if w.name.startswith(prefix)}
    pn = [name + '.weight' for name in ('hc_ffn_down', 'hc_ffn_up', 'hc_ffn_inject', 'hc_ffn_norm', 'ffn_gate_inp')]
    p = packed_weights(pack, [prefix + n for n in pn])
    dw, uw, iw, nw, rw = (p[prefix + n] for n in pn)
    f32 = lambda name, shape: read(path, name + '.f32', '<f4', shape).astype('f8')
    x = f32('input', (t, d))
    ids = read(path, 'experts.i32', '<i4', (t, k))
    ww = f32('weights', (t, k))
    if np.any(ids < 0) or np.any(ids >= ne) or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError('invalid routed expert indices')
    y_gpu = f32('down', (t, k, d))
    i8 = read(path, 'input.i8', np.dtype([('s', '<f4'), ('q', 'i1', 32)]), (t, d // 32))
    h15 = read(path, 'h.h15', np.dtype([('s', '<f4'), ('hi', 'i1', 32), ('lo', 'i1', 32)]), (t, k, f // 32))
    x8 = (i8['s'].astype('f8')[..., None] * i8['q']).reshape(t, d)
    h_gpu = (h15['s'].astype('f8')[..., None] * (254 * h15['hi'].astype('i4') + h15['lo'])).reshape(t, k, f)
    x16 = quantize(x, 16, 127, half_scale=True)
    y0, y8, y16, y8_h15, y_given_h = [np.empty_like(y_gpu) for _ in range(5)]
    h8, h8_h15 = [np.empty_like(h_gpu) for _ in range(2)]
    gate0, up0, gate8, up8 = [np.empty_like(h_gpu) for _ in range(4)]
    wg, wu, wd = (wdict[f'ffn_{label}_exps.weight'] for label in ('gate', 'up', 'down'))
    for expert in np.unique(ids):
        r, slot = np.where(ids == expert)
        g, u, down = (dequantize(w.data[expert], w.tensor_type).astype('f8') for w in (wg, wu, wd))

        def contractions(inputs):
            a, b = inputs[r] @ g.T, inputs[r] @ u.T
            return a, b, a * sigmoid(a) * b

        gate0[r, slot], up0[r, slot], full = contractions(x)
        gate8[r, slot], up8[r, slot], h = contractions(x8)
        h8[r, slot] = h
        hr = quantize(h, 32, 32258)
        h8_h15[r, slot] = hr
        y0[r, slot], y8[r, slot], y16[r, slot], y8_h15[r, slot], y_given_h[r, slot] = (
            a @ down.T for a in (full, h, contractions(x16)[2], hr, h_gpu[r, slot]))
    xb = x.reshape(t, -1, 32)
    peak = np.abs(xb).max(axis=-1)
    ratio = peak / np.maximum(np.sqrt(np.mean(xb**2, axis=-1)), np.finfo('f8').tiny)
    qerr = np.sum((x8.reshape(xb.shape) - xb)**2, axis=-1)
    outliers = ratio >= np.percentile(ratio, 90)
    shared_dt = meta['shared_dtype']
    shared = read(path, 'shared.' + shared_dt, '<f2' if shared_dt == 'f16' else '<f4', (t, d)).astype('f8')
    shared = shared * sigmoid(f32('shared-gate', (t, 1)))
    combined = f32('combined', (t, d))

    def weighted(y):
        return np.sum(ww[..., None] * y, axis=1)

    router = f32('router', (t, ne))
    ideal_router = x @ rw.T
    half_router = x.astype('f2').astype('f8') @ rw.astype('f2').astype('f8').T
    def router_top(x):
        return np.argsort(-x, axis=1, kind='stable')[:, :k]

    rank_gpu = router_top(router)
    np.testing.assert_array_equal(np.sort(rank_gpu, axis=1), np.sort(ids, axis=1))
    router_fp64 = router_top(ideal_router)
    route_overlap = lambda a, b: [len(np.intersect1d(l, r)) for l, r in zip(a, b, strict=True)]
    source_rw = dequantize(wdict[pn[-1]].data, wdict[pn[-1]].tensor_type).astype('f8')
    source_router = x @ source_rw.T
    router_source_top = router_top(source_router)
    router_report = {'gpu_given_half_operands': error(half_router, router), 'half_conversion': error(ideal_router, half_router),
                     'source_to_packed_weights_given_same_input': error(source_router, ideal_router),
                     'shared_with_same_input_fp64': route_overlap(router_fp64, ids),
                     'shared_with_same_input_and_source_weights_fp64': route_overlap(router_source_top, ids),
                     'candidate_margin': np.diff(np.sort(router, axis=1)[:, -k-1:-k+1], axis=1).ravel().tolist()}
    if reference is not None:
        bounds = json.loads((reference / 'chunk.json').read_text())
        start = meta['first'] - bounds['start']
        if start < 0 or meta['first'] + t > bounds['stop']:
            raise ValueError('MoE sample falls outside independent reference chunk')
        ref_ids = np.load(reference / f'ffn_moe_topk-{meta["layer"]}.npy', allow_pickle=False)[start:start+t].reshape(ids.shape)
        router_report['shared_with_independent_model'] = route_overlap(ref_ids, ids)
        router_report['same_input_fp64_shared_with_independent_model'] = route_overlap(ref_ids, router_fp64)
        router_report['same_input_and_source_weights_fp64_shared_with_independent_model'] = route_overlap(ref_ids, router_source_top)

    resid = f32('hc-residual-in', (t, nstream, d))
    scale = 1 / np.sqrt(np.mean(resid**2, axis=-1) + eps)
    rs = f32('hc-scale', scale.shape)
    xn = resid * scale[..., None] * nw.reshape(nstream, d)
    xn_observed = resid * rs[..., None] * nw.reshape(nstream, d)
    norm_shape = (t, nstream*d)
    if (path / 'hc-normalized.f16').is_file():
        xn16 = read(path, 'hc-normalized.f16', '<f2', norm_shape).astype('f8')
    else:
        xn16 = bf16(read(path, 'hc-normalized.bf16', '<u2', norm_shape))
    lo = f32('hc-down', (t, rank))
    lo_scaled = lo/nstream
    lo16 = bf16(read(path, 'hc-silu.bf16', '<u2', lo.shape))
    up_half = (path / 'hc-up.f16').is_file()
    up = read(path, 'hc-up.f16' if up_half else 'hc-up.f32', '<f2' if up_half else '<f4', norm_shape).astype('f8')
    ij = f32('hc-inject', (t, nstream))
    out = f32('hc-residual-out', resid.shape)
    src_dw, src_uw, src_iw = (dequantize(wdict[n].data, wdict[n].tensor_type).astype('f8') for n in pn[:3])
    maybe_half = lambda a: a.astype('f2').astype('f8') if up_half else a

    def hc_mix(norm, gate):
        return np.mean(norm * sigmoid(gate.reshape(resid.shape)), axis=1)

    ideal_lo = (xn.reshape(norm_shape) @ src_dw.T) / nstream
    hc = {'rms_scale': error(scale, rs), 'normalized_projection_input_representation': error(xn.reshape(norm_shape), xn16),
          'source_to_packed_weight': {label: error(src, packed) for label, src, packed in (
              ('down', src_dw, dw), ('up', src_uw, uw), ('inject', src_iw, iw))},
          'down_given_projected_input': error(xn16 @ dw.astype('f2').astype('f8').T, lo),
          'silu_with_bf16_store_given_actual_down': error(lo_scaled * sigmoid(lo_scaled), lo16),
          'up_given_actual_silu': error(maybe_half(lo16) @ maybe_half(uw).T, up),
          'inject_given_projected_input': error(xn16 @ iw.astype('f2').astype('f8').T, ij),
          'mix_given_actual_norm_and_gate': error(hc_mix(xn_observed, up), x),
          'mix_end_to_end_same_residual': error(hc_mix(xn, (ideal_lo * sigmoid(ideal_lo)) @ src_uw.T), x),
          'residual_update_given_actual_gate_and_moe': error(2 * sigmoid(ij[..., None]/nstream) * combined[:, None, :], out - resid)}
    return {'fixture': meta, 'formats': [w.tensor_type.name for w in (wg, wu, wd)], 'router': router_report, 'hc': hc,
            'representation': {'q8': error(x, x8), 'q8x16_fp16_scale': error(x, x16),
                               'peak_to_rms_p50_p90_p99': np.percentile(ratio, [50, 90, 99]).tolist(),
                               'error_energy_in_top_peak_to_rms_decile': float(qerr[outliers].sum()/qerr.sum()),
                               'actual_codes_zero_fraction': float(np.mean(i8['q'] == 0))},
            'operator': {'gate_input_quantization': error(gate0, gate8), 'up_input_quantization': error(up0, up8),
                         'down_input_quantization': error(y0, y8), 'down_input_q8x16_counterfactual': error(y0, y16),
                         'h15_representation_model': error(h8, h8_h15), 'fused_gate_up_swiglu_given_q8_and_ideal_h15': error(h8_h15, h_gpu),
                         'down_arithmetic_given_gpu_h15': error(y_given_h, y_gpu), 'down_end_to_end': error(y0, y_gpu),
                         'down_propagated_h15_representation_model': error(y8, y8_h15),
                         'weighted_routed_input_quantization': error(weighted(y0), weighted(y8)),
                         'weighted_routed_end_to_end': error(weighted(y0), weighted(y_gpu)),
                         'combine_arithmetic_given_same_down_and_shared': error(weighted(y_gpu)+shared, combined)},
            'fixture_sha256': {p.name: sha256(p) for p in sorted(path.iterdir())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    dense = sub.add_parser('gemm')
    dense.add_argument('base', type=Path)
    dense.add_argument('--sample', type=int, default=256)
    dense.add_argument('--original-weight', type=Path)
    dense.set_defaults(run=lambda a: gemm(a.base, a.sample, a.original_weight))
    attn = sub.add_parser('qsa')
    attn.add_argument('path', type=Path)
    attn.add_argument('--reference-chunk', type=Path, help='optional independent reference chunk for a cross-model selection comparison')
    attn.add_argument('--reference-layer', type=int, help='layer shared by the captured and independent selection')
    attn.set_defaults(run=lambda a: qsa(a.path, a.reference_chunk, a.reference_layer))
    for name, fn in [('pack-gdn', pack_gdn), ('gdn', gdn)]:
        wy = sub.add_parser(name)
        wy.add_argument('chunk', type=Path)
        wy.add_argument('layer', type=int)
        wy.add_argument('artifact', type=Path)
        wy.set_defaults(run=lambda a, fn=fn: fn(a.chunk, a.layer, a.artifact))
    routed = sub.add_parser('moe')
    for name in ('path', 'trunk', 'pack'):
        routed.add_argument(name, type=Path)
    routed.add_argument('--reference-chunk', type=Path)
    routed.set_defaults(run=lambda a: moe(a.path, a.trunk, a.pack, a.reference_chunk))
    args = parser.parse_args()
    print(json.dumps(args.run(args), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
