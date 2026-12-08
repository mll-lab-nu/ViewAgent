"""Text-only shortcut battery for V2P options -- the acceptance check of the option generator.

    python -m view_agent.envs._common.data_processing.option_bias_check \
        --corpus ours=<root> --corpus released=<root> --splits train,dev,test \
        --max_rate 0.30 --out option_bias.json

Each rule picks among a V2P question's four options by their text alone; its score is the
expected accuracy with ties broken uniformly at random (chance 25%). The ten rules of an earlier
audit of these options are reproduced exactly: shortest,
longest, most_turns, first_action_odd (only on a 3:1 first-action split, else uniform),
typical_bigram / typical_unigram (add-one bigram / unigram model of the corpus's train
answers, mean log-likelihood with BOS/EOS over the 12-action vocabulary; in-sample on train),
fewest_distinct, fewest_opposite_pairs, avoid_vertical, most_canonical (axis-order
regularity: inversions of the fixed axis order plus axes used in both directions). Added:
centrality (medoid by L1 distance of the signed per-axis counts, by edit distance; the
option nearest the median length), training-answer membership on dev / test (pick an option
that is / is not some train answer), and a logistic model of per-option features fitted on
train (needs scikit-learn; skipped otherwise).

The first ``--corpus`` is the one under test: the exit status is 1 when a gated rule exceeds
``--max_rate`` on any split. The others are printed beside it for reference.
"""
from __future__ import annotations

import argparse
import collections as C
import json
import math
import statistics as S
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

LETTERS = "ABCD"
# ---- reproduced verbatim from the original V2P option-bias analysis script ----
AXIS = {'turn_left': 0, 'turn_right': 0, 'look_up': 1, 'look_down': 1,
        'rotate_ccw': 2, 'rotate_cw': 2, 'move_forward': 3, 'move_backward': 3,
        'move_right': 4, 'move_left': 4, 'move_up': 5, 'move_down': 5}
OPPOSITE = dict(zip(['turn_left', 'turn_right', 'look_up', 'look_down', 'move_forward',
                     'move_backward', 'move_left', 'move_right', 'move_up', 'move_down'],
                    ['turn_right', 'turn_left', 'look_down', 'look_up', 'move_backward', 'move_forward',
                     'move_right', 'move_left', 'move_down', 'move_up']))
OPPOSITE.update(rotate_ccw='rotate_cw', rotate_cw='rotate_ccw')


def opts(r):
    return r['meta']['option_action_seq_names']


def gtseq(r):
    return r['meta'].get('gt_action_seq_names', opts(r)[r['gt_answer']])


def features(seq):
    axes = [AXIS[a] for a in seq]
    inversions = sum(axes[i] > axes[j] for i in range(len(seq)) for j in range(i + 1, len(seq)))
    mixed = sum(len({a for a in seq if AXIS[a] == k}) > 1 for k in range(6))
    adjacent = sum(OPPOSITE[a] == b for a, b in zip(seq, seq[1:]))
    return {'length': len(seq), 'distinct': len(set(seq)),
            'turns': sum(a.startswith('turn_') for a in seq),
            'vertical': any(a in ('move_up', 'move_down') for a in seq),
            'look': any(a in ('look_up', 'look_down') for a in seq),
            'roll': any(a in ('rotate_cw', 'rotate_ccw') for a in seq),
            'rare_any': any(a in ('move_up', 'move_down', 'look_up', 'look_down') for a in seq),
            'opposite_adjacent': adjacent > 0, 'opposite_pairs': adjacent,
            'mixed_axis_directions': mixed, 'order_inversions': inversions,
            'canonical': inversions == 0 and mixed == 0}


class Typical:
    def __init__(self, rows):
        self.bi = C.Counter(); self.pre = C.Counter(); self.uni = C.Counter()
        for r in rows:
            seq = gtseq(r); self.uni.update(seq)
            for a, b in zip(['<BOS>'] + seq, seq + ['<EOS>']):
                self.bi[a, b] += 1; self.pre[a] += 1

    def bigram(self, seq):
        return sum(math.log((self.bi[a, b] + 1) / (self.pre[a] + 13))
                   for a, b in zip(['<BOS>'] + seq, seq + ['<EOS>'])) / (len(seq) + 1)

    def unigram(self, seq):
        return sum(math.log((self.uni[a] + 1) / (sum(self.uni.values()) + 12)) for a in seq) / max(1, len(seq))


def candidates(values, maximize=False):
    v = (max if maximize else min)(values.values())
    return [l for l, x in values.items() if abs(x - v) < 1e-12]


def heuristics(options, fs, typical):
    first = C.Counter(s[0] if s else '<EMPTY>' for s in options.values())
    odd = [l for l, s in options.items() if first[s[0] if s else '<EMPTY>'] == 1]
    if sorted(first.values()) != [1, 3]:
        odd = list(LETTERS)
    return {'shortest': candidates({l: f['length'] for l, f in fs.items()}),
            'longest': candidates({l: f['length'] for l, f in fs.items()}, True),
            'most_turns': candidates({l: f['turns'] for l, f in fs.items()}, True),
            'first_action_odd': odd,
            'typical_bigram': candidates({l: typical.bigram(s) for l, s in options.items()}, True),
            'typical_unigram': candidates({l: typical.unigram(s) for l, s in options.items()}, True),
            'fewest_distinct': candidates({l: f['distinct'] for l, f in fs.items()}),
            'fewest_opposite_pairs': candidates({l: f['opposite_pairs'] for l, f in fs.items()}),
            'avoid_vertical': candidates({l: int(f['vertical']) for l, f in fs.items()}),
            'most_canonical': candidates({l: f['order_inversions'] + f['mixed_axis_directions'] for l, f in fs.items()})}
# ---- end of the reproduced rules ----


BATTERY = ('shortest', 'longest', 'most_turns', 'first_action_odd', 'typical_bigram', 'typical_unigram',
           'fewest_distinct', 'fewest_opposite_pairs', 'avoid_vertical', 'most_canonical')
EXTRA = ('medoid_L1', 'medoid_edit', 'mid_length', 'not_train_answer', 'is_train_answer', 'learned')
POSITIVE = {'turn_right', 'look_up', 'rotate_cw', 'move_forward', 'move_right', 'move_up'}


def _signed(seq: Sequence[str]) -> List[int]:
    v = [0] * 6
    for a in seq:
        v[AXIS[a]] += 1 if a in POSITIVE else -1
    return v


def _lev(a: Sequence[str], b: Sequence[str]) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def _extra_rules(options: Dict[str, List[str]], train_answers: Optional[set]) -> Dict[str, List[str]]:
    vec = {l: _signed(s) for l, s in options.items()}
    l1 = {l: sum(sum(abs(x - y) for x, y in zip(vec[l], vec[m])) for m in options if m != l) for l in options}
    ed = {l: sum(_lev(options[l], options[m]) for m in options if m != l) for l in options}
    lens = sorted(len(s) for s in options.values())
    mid = (lens[1] + lens[2]) / 2
    out = {'medoid_L1': candidates(l1), 'medoid_edit': candidates(ed),
           'mid_length': candidates({l: abs(len(s) - mid) for l, s in options.items()})}
    if train_answers is not None:
        inside = [l for l, s in options.items() if tuple(s) in train_answers]
        outside = [l for l in options if l not in inside]
        out['not_train_answer'] = outside or list(options)
        out['is_train_answer'] = inside or list(options)
    return out


def _option_features(options: Dict[str, List[str]], typical: Typical) -> Dict[str, List[float]]:
    lens = {l: len(s) for l, s in options.items()}
    out = {}
    for l, s in options.items():
        f, v = features(s), _signed(s)
        others = [m for m in options if m != l]
        x = [len(s), len(s) - S.mean(lens[m] for m in others), f['distinct'], f['turns'], int(f['vertical']),
             int(f['look']), typical.bigram(s), typical.unigram(s),
             sum(sum(abs(a - b) for a, b in zip(v, _signed(options[m]))) for m in others),
             sum(_lev(s, options[m]) for m in others), sum(options[m][:1] == s[:1] for m in others)]
        x += [abs(t) for t in v] + [(t > 0) - (t < 0) for t in v]
        x += [int(bool(s) and s[0] == a) for a in sorted(AXIS)]
        out[l] = x
    return out


def _learned(train: List[Dict[str, Any]], evals: Dict[str, List[Dict[str, Any]]], typical: Typical):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {sp: None for sp in evals}
    X, y = [], []
    for r in train:
        for l, x in _option_features(opts(r), typical).items():
            X.append(x)
            y.append(int(l == r['gt_answer']))
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(max_iter=2000).fit(scaler.transform(X), y)
    out = {}
    for sp, rows in evals.items():
        hits = []
        for r in rows:
            F = _option_features(opts(r), typical)
            ls = list(F)
            score = model.decision_function(scaler.transform([F[l] for l in ls]))
            best = max(score)
            cs = [l for l, sc in zip(ls, score) if abs(sc - best) < 1e-12]
            hits.append(int(r['gt_answer'] in cs) / len(cs))
        out[sp] = S.mean(hits) if hits else None
    return out


def _read(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def audit_corpus(root: Path, splits: Sequence[str], learned: bool = True) -> Dict[str, Any]:
    rows = {sp: _read(root / f'view_to_path_{sp}.jsonl') for sp in splits}
    train = rows.get('train') or _read(root / 'view_to_path_train.jsonl')
    typical = Typical(train)
    train_answers = {tuple(gtseq(r)) for r in train}
    out: Dict[str, Any] = {}
    for sp, rs in rows.items():
        credit = C.defaultdict(list)
        gt_len, d_len = [], []
        for r in rs:
            options = opts(r)
            g = r['gt_answer']
            for l, s in options.items():
                assert f'{l}. [{", ".join(s)}]' in r['prompt'], f"{r['sample_id']}: option text not in prompt"
                (gt_len if l == g else d_len).append(len(s))
            fs = {l: features(s) for l, s in options.items()}
            rules = heuristics(options, fs, typical)
            rules.update(_extra_rules(options, train_answers if sp != 'train' else None))
            for h, cs in rules.items():
                credit[h].append(int(g in cs) / len(cs))
        out[sp] = {'n': len(rs), 'gt_len_mean': round(S.mean(gt_len), 3),
                   'distractor_len_mean': round(S.mean(d_len), 3),
                   'rules': {h: S.mean(v) for h, v in credit.items()}}
    if learned and 'train' in rows:
        for sp, acc in _learned(train, {sp: rs for sp, rs in rows.items() if sp != 'train'}, typical).items():
            if acc is not None:
                out[sp]['rules']['learned'] = acc
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--corpus', action='append', required=True, metavar='NAME=ROOT',
                    help='repeatable; the first is the corpus under test')
    ap.add_argument('--splits', default='train,dev,test')
    ap.add_argument('--max_rate', type=float, default=0.30)
    ap.add_argument('--gate', default=','.join(BATTERY + EXTRA),
                    help='rules that must stay at or below --max_rate (default: all)')
    ap.add_argument('--no_learned', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    splits = [s for s in args.splits.split(',') if s]
    corpora = [c.split('=', 1) for c in args.corpus]
    result: Dict[str, Any] = {'max_rate': args.max_rate, 'corpora': {}}
    for name, root in corpora:
        result['corpora'][name] = {'root': root, 'splits': audit_corpus(Path(root), splits, not args.no_learned)}
    gate = [g for g in args.gate.split(',') if g]
    under_test = corpora[0][0]
    failures = []
    for sp, d in result['corpora'][under_test]['splits'].items():
        for h in gate:
            v = d['rules'].get(h)
            if v is not None and v > args.max_rate:
                failures.append(f'{sp}:{h}={100 * v:.1f}%')
    result['under_test'] = under_test
    result['failures'] = failures
    result['ok'] = not failures
    names = [n for n, _ in corpora]
    rules = list(BATTERY + EXTRA)
    header = '| rule | ' + ' | '.join(f'{n} {sp}' for n in names for sp in splits) + ' |'
    print(header)
    print('|' + '---|' * (1 + len(names) * len(splits)))
    for h in rules:
        cells = []
        for n in names:
            for sp in splits:
                v = result['corpora'][n]['splits'][sp]['rules'].get(h)
                cells.append('-' if v is None else f'{100 * v:.1f}')
        print(f'| {h} | ' + ' | '.join(cells) + ' |')
    print(f"{under_test}: {'ok' if not failures else 'FAIL ' + ', '.join(failures)} (max_rate {args.max_rate})")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
