"""Reply-format split of an MCQ eval dump: the reply classes of the paper's format analysis, plus the
numbers Table 7 reports -- accuracy, share of letter replies, accuracy among letter replies (95% Wilson intervals),
replies cut at the token cap, and mean reply length.

    python format_split.py <OUT>/rollouts tag_scannet_dev_p2v tag_scannet_dev_v2p [--json out.json]

Classes (first <action> block of the first assistant text): letter = answer(X) or a bare X with
X in A-D; nav_actions = camera actions; answer_other = another answer(...); other = anything else (no tag, ...).

Each reply the environment parsed (the step info's raw_response) is also re-scored under both answer rules with the
production parsers: strict = the paper's answer(x) rule (parse_no_tool_action_str of the env's format; the P2V / V2P
rule), lenient = the MindCube rule (parse_mindcube_answer: answer(x), a bare letter, or the letter with its option
text), against the row's gt_answer; "form" splits the first <action> block into answer_x / bare_letter / letter_text /
nav / no_action / other. --jsonl-root maps a dump's jsonl path that does not exist here (a remote job's) to the file
of the same name below that directory. Needs view_agent and VAGEN importable (the pinned env).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter

REPO = os.environ.get("VA_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
_PARSERS = None
_JSONL = {}


def parsers():
    global _PARSERS
    if _PARSERS is None:
        for q in (f"{REPO}/VAGEN/verl", f"{REPO}/VAGEN", REPO):
            if q not in sys.path:
                sys.path.insert(0, q)
        from view_agent.envs._common.parse import parse_no_tool_action_str
        from view_agent.envs.mindcube.env import parse_mindcube_answer
        _PARSERS = (parse_no_tool_action_str, parse_mindcube_answer)
    return _PARSERS


def jsonl_rows(path, root=None):
    if path not in _JSONL:
        local = path
        if not os.path.exists(local) and root:
            hits = sorted(glob.glob(os.path.join(root, "**", os.path.basename(path)), recursive=True))
            if len(hits) != 1:
                raise SystemExit(f"{path}: {len(hits)} files of that name below {root}")
            local = hits[0]
        _JSONL[path] = [json.loads(l) for l in open(local, encoding="utf-8") if l.strip()]
    return _JSONL[path]


def form(raw):
    m = re.search(r"<action>(.*?)</action>", raw or "", re.S | re.I)
    if not m:
        return "no_action"
    a = m.group(1).strip().rstrip("|").strip()
    if re.fullmatch(r"answer\(\s*[A-Da-d]\w*\s*\)", a):
        return "answer_x"
    if re.fullmatch(r"[A-Da-d]", a):
        return "bare_letter"
    if re.fullmatch(r"[A-Da-d]\s*[.):]\s*[^<|]*", a):
        return "letter_text"
    if re.search(r"move_|turn_|look_", a):
        return "nav"
    return "other"


def rescore(m, root=None):
    """(form, strict ok, strict correct, lenient ok, lenient correct) of one rollout's parsed reply."""
    strict_parse, lenient_parse = parsers()
    infos = m.get("infos") or []
    raw = next((x.get("raw_response") for x in infos if isinstance(x, dict) and "raw_response" in x), None)
    idx = next((x.get("jsonl_idx") for x in infos if isinstance(x, dict) and "jsonl_idx" in x), None)
    cfg = m.get("env_config") or {}
    if raw is None or idx is None or not cfg.get("jsonl_path"):
        return None
    gold = str(jsonl_rows(cfg["jsonl_path"], root)[idx].get("gt_answer") or "").strip().lower()[:1]
    fmt = cfg.get("format", "answer")
    out = [form(raw)]
    for parse in (lambda r: strict_parse(r, format=fmt), lambda r: lenient_parse(r, fmt)):
        ok, ans = parse(raw)
        out += [bool(ok), bool(ok) and bool(ans) and bool(gold) and ans.strip().lower()[:1] == gold]
    return tuple(out)


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def classify(text):
    m = re.search(r"<action>(.*?)</action>", text, re.S)
    a = m.group(1).strip() if m else ""
    if re.fullmatch(r"answer\(\s*[A-D]\s*\)", a) or re.fullmatch(r"[A-D]", a):
        return "letter"
    if re.search(r"move_|turn_|look_", a):
        return "nav_actions"
    if a.startswith("answer("):
        return "answer_other"
    return "other"


def split_tag(d, root=None):
    n, ok, lengths, cut = Counter(), Counter(), [], 0
    forms, rs = Counter(), Counter()
    for e in sorted(os.listdir(d)):
        p, q = os.path.join(d, e, "assistant_texts.json"), os.path.join(d, e, "metrics.json")
        if not (os.path.exists(p) and os.path.exists(q)):
            continue
        t = json.load(open(p))
        t = t[0] if isinstance(t, list) and t else t
        t = t if isinstance(t, str) else json.dumps(t)
        m = json.load(open(q))
        k = classify(t)
        n[k] += 1
        ok[k] += bool(m.get("success"))
        r = rescore(m, root)
        if r is not None:
            f_, s_ok, s_c, l_ok, l_c = r
            forms[f_] += 1
            rs["n"] += 1
            rs["strict_ok"] += s_ok
            rs["strict_correct"] += s_c
            rs["lenient_ok"] += l_ok
            rs["lenient_correct"] += l_c
            rs["official_eq_strict"] += bool(m.get("success")) == s_c
            rs["official_eq_lenient"] += bool(m.get("success")) == l_c
        lengths.append(len(t))
        turns = m.get("per_turn") or m.get("turns") or []
        if m.get("finish_reason") == "length" or any((x or {}).get("finish_reason") == "length" for x in turns
                                                     if isinstance(x, dict)):
            cut += 1
    tot, tok = sum(n.values()), sum(ok.values())
    lt, lok = n["letter"], ok["letter"]
    return {"n": tot, "correct": tok, "acc": 100 * tok / tot if tot else None, "acc_ci": wilson(tok, tot),
            "letter_n": lt, "letter_share": 100 * lt / tot if tot else None, "letter_share_ci": wilson(lt, tot),
            "letter_acc": 100 * lok / lt if lt else None, "letter_acc_ci": wilson(lok, lt),
            "classes": {k: {"n": n[k], "correct": ok[k]} for k in n}, "finish_length": cut,
            "mean_chars": sum(lengths) / len(lengths) if lengths else None,
            "rules": _rules(rs, forms)}


def _rules(rs, forms):
    k = rs["n"]
    if not k:
        return None
    pc = lambda x: 100 * x / k
    out = {"n": k, "forms": dict(forms), "official_eq_strict": rs["official_eq_strict"],
           "official_eq_lenient": rs["official_eq_lenient"]}
    for rule in ("strict", "lenient"):
        out[rule] = {"format_share": pc(rs[f"{rule}_ok"]), "format_n": rs[f"{rule}_ok"],
                     "correct": rs[f"{rule}_correct"], "acc": pc(rs[f"{rule}_correct"]),
                     "acc_ci": wilson(rs[f"{rule}_correct"], k)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--jsonl-root", default=None)
    a = ap.parse_args()
    out = {}
    for tag in a.tags:
        d = os.path.join(a.base, tag)
        if not os.path.isdir(d):
            print(tag, "missing")
            continue
        r = out[tag] = split_tag(d, a.jsonl_root)
        f = lambda x: "-" if x is None else f"{x:.1f}"
        print(f"{tag}: acc {f(r['acc'])} ({r['correct']}/{r['n']}), letter replies {f(r['letter_share'])}% "
              f"({r['letter_n']}), acc among letter {f(r['letter_acc'])}, cut at cap {r['finish_length']}, "
              f"mean {f(r['mean_chars'])} chars, classes {r['classes']}")
        u = r["rules"]
        if u:
            print(f"{tag}: strict rule format {f(u['strict']['format_share'])}% acc {f(u['strict']['acc'])} "
                  f"({u['strict']['correct']}/{u['n']}) | lenient rule format {f(u['lenient']['format_share'])}% acc "
                  f"{f(u['lenient']['acc'])} ({u['lenient']['correct']}/{u['n']}) | forms {u['forms']} | official = strict "
                  f"{u['official_eq_strict']}/{u['n']}, = lenient {u['official_eq_lenient']}/{u['n']}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
