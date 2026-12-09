#!/usr/bin/env python3
"""Score the fixed-token Strata CLI's FP32 logits against an independent Workstation archive."""

import argparse
import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def log_normalize(x):
    shifted = np.asarray(x, dtype=np.float64) - np.max(x)
    return shifted - np.log(np.exp(shifted).sum())


def top_k(x, k):
    # Set comparisons at the boundary must use the same tie-break in both arms.
    cutoff = np.partition(x, -k)[-k]
    above = np.flatnonzero(x > cutoff)
    ties = np.flatnonzero(x == cutoff)[:k - len(above)]
    return set(np.concatenate((above, ties)).tolist())


def score(reference, candidate, target, ks):
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError('non-finite logits')
    lp, lq = log_normalize(reference), log_normalize(candidate)
    p = np.exp(lp)
    delta = lq - lp
    center = np.dot(p, delta)
    best = int(reference.argmax())
    second = np.partition(reference, -2)[-2]
    value = candidate[best]
    return {
        'target': target,
        'kld': float(-center),
        'weighted_centered_logit_variance': float(np.dot(p, (delta - center)**2)),
        'reference_nll': float(-lp[target]),
        'candidate_nll': float(-lq[target]),
        'reference_top1': best,
        'candidate_top1': int(candidate.argmax()),
        'reference_top1_probability': float(p[best]),
        'candidate_probability_of_reference_top1': float(np.exp(lq[best])),
        'reference_margin': float(np.float64(reference[best]) - second),
        'candidate_margin_for_reference_top1': float(np.float64(value) - max(
            candidate[:best].max(initial=-np.inf), candidate[best+1:].max(initial=-np.inf))),
        'candidate_rank_of_reference_top1': int(1 + np.count_nonzero(candidate > value)
                                                + np.count_nonzero(candidate[:best] == value)),
        'top_k_shared': {str(k): len(top_k(reference, k) & top_k(candidate, k)) for k in ks},
    }


def summarize(rows, ks):
    kl = np.array([row['kld'] for row in rows])
    ref = np.mean([row['reference_nll'] for row in rows])
    cand = np.mean([row['candidate_nll'] for row in rows])
    ranks = np.array([row['candidate_rank_of_reference_top1'] for row in rows])
    high_margin = [row for row in rows if row['reference_margin'] >= 1.0]
    return {
        'rows': len(rows),
        'kld': {'mean': float(kl.mean()), **{f'p{q}': float(np.percentile(kl, q)) for q in (50, 95, 99)},
                'max': float(kl.max())},
        'weighted_centered_logit_rms': float(np.sqrt(np.mean([
            row['weighted_centered_logit_variance'] for row in rows]))),
        'reference_nll': float(ref), 'candidate_nll': float(cand), 'delta_nll': float(cand - ref),
        'top1_agreement': float(np.mean(ranks == 1)),
        'reference_top1_candidate_rank': {'median': float(np.median(ranks)), 'max': int(ranks.max())},
        'high_margin_reference_top1': {'margin_at_least': 1.0, 'rows': len(high_margin),
                                       'changed': sum(r['candidate_rank_of_reference_top1'] != 1 for r in high_margin)},
        'top_k_agreement': {str(k): {'exact_set_rate': float(np.mean([r['top_k_shared'][str(k)] == k for r in rows])),
                                    'mean_fraction_shared': float(np.mean([r['top_k_shared'][str(k)] for r in rows])/k)}
                            for k in ks},
    }


def reference_rows(run, start, stop):
    ranges = sorted((int(p.name), p) for p in run.iterdir() if p.is_dir() and p.name.isdecimal())
    for end, path in ranges:
        if end <= start:
            continue
        chunk = json.loads((path / 'chunk.json').read_text())
        if chunk['start'] >= stop:
            break
        positions = np.load(path / 'logit_positions.npy', allow_pickle=False).reshape(-1)
        logits = np.load(path / 'logits.npy', mmap_mode='r', allow_pickle=False)
        for pos, row in zip(positions, logits, strict=True):
            if not chunk['start'] <= pos < chunk['stop']:
                raise ValueError(f'{path}: scoring position {pos} is outside its chunk')
            if start <= pos < stop:
                yield int(pos), row


def compare(run, candidate, prompt_file, follow_file, ks):
    meta = json.loads((run / 'manifest.json').read_text())
    prompt = [int(t) for t in prompt_file.read_text().split()]
    follow = [int(t) for t in follow_file.read_text().split()]
    if not prompt or not follow or len(prompt) != meta['prompt_length'] or prompt + follow != meta['tokens']:
        raise ValueError('candidate tokens or prompt boundary differ from the reference')
    start, stop = len(prompt) - 1, len(prompt) + len(follow) - 1
    ref = iter(reference_rows(run, start, stop))
    first = next(ref, None)
    if first is None:
        raise ValueError('no corresponding reference logits')
    vocab, = first[1].shape
    if vocab < max(2, *ks) or any(t < 0 or t >= vocab for t in follow):
        raise ValueError('invalid target or Top-K for this vocabulary')
    # Strata writes the prompt's prediction, then one row after consuming each
    # forced token. The final row has no next target in this input.
    expected_bytes = (len(follow) + 1) * vocab * 4
    if candidate.stat().st_size != expected_bytes:
        raise ValueError(f'{candidate}: expected {expected_bytes} bytes including the final unscored row')
    data = np.memmap(candidate, dtype='<f4', mode='r', shape=(len(follow) + 1, vocab))
    rows = []
    for pos, (ref_pos, ref_row), cand_row, target in zip(range(start, stop), chain([first], ref), data[:-1], follow, strict=True):
        if pos != ref_pos or ref_row.shape != (vocab,) or ref_row.dtype != np.float32:
            raise ValueError(f'invalid reference row for position {pos}: got position {ref_pos}, {ref_row.shape}, {ref_row.dtype}')
        rows.append({'position': pos, **score(ref_row, cand_row, target, ks)})
    ranges = {'first_prediction': rows[:1], 'continuation_predictions': rows[1:],
              'continuation_predictions_1_to_63': rows[1:64], 'continuation_predictions_64_plus': rows[64:]}
    result = {
        'schema_version': 1,
        'reference': {'path': str(run), 'manifest_sha256': sha256(run / 'manifest.json'),
                      'source_sha256': meta['source_sha256'], 'ple_sha256': meta['ple_sha256']},
        'candidate': {'path': str(candidate), 'sha256': sha256(candidate), 'scored_positions': [start, stop-1],
                      'unscored_final_position': stop},
        'tokens': {'prompt': {'path': str(prompt_file), 'sha256': sha256(prompt_file), 'count': len(prompt)},
                   'follow': {'path': str(follow_file), 'sha256': sha256(follow_file), 'count': len(follow)}},
        'summary': summarize(rows, ks),
        'by_origin': {key: summarize(group, ks) for key, group in ranges.items() if group},
        'first_prediction': rows[0],
        'worst_kld': sorted(rows, key=lambda r: r['kld'], reverse=True)[:8],
    }
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('reference', 'candidate', 'prompt', 'follow'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--rows', type=Path, help='optional per-position JSON Lines')
    args = parser.parse_args()
    result, rows = compare(args.reference, args.candidate, args.prompt, args.follow, (5, 10))
    if args.rows:
        with args.rows.open('x') as output:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=output)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
