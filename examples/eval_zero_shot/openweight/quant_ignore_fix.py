#!/usr/bin/env python3
"""Remove entries from the FP8 not-converted list of a downloaded checkpoint's config.json (a model-specific loading fix).

    python openweight/quant_ignore_fix.py MODEL_DIR PATTERN
        Every entry of quantization_config.modules_to_not_convert / ignored_layers (top level, else text_config) that
        PATTERN (a regular expression) matches as a whole is removed from MODEL_DIR/config.json. The original stays as
        MODEL_DIR/config.json.orig and the fix always starts from it (a second run changes nothing);
        MODEL_DIR/.ow_quant_fix.json records the removed entries, the counts and both files' sha256. Exits 1 when no
        entry matches: a pattern that does not fit the checkpoint fails instead of serving the config unchanged.

Used by the profile field quant_ignore_drop (openweight_models.yaml; eval_openweight.sh runs it after the download).
interns2_397b: the checkpoint stores linear_attn.in_proj_qkv / in_proj_z / out_proj as FP8 with 128 x 128 block
scales, but its config lists the whole modules model.language_model.layers.N.linear_attn as not converted. SGLang
0.5.13 matches that list on module-path prefixes, so it serves those projections unquantised and drops their scales
(server log: "... weight_scale_inv not found in params_dict"), and the replies are noise from the first token.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys

KEYS = ("modules_to_not_convert", "ignored_layers")


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("pattern")
    a = ap.parse_args()
    pat = re.compile(a.pattern)
    cfg_path = os.path.join(a.model_dir, "config.json")
    orig = cfg_path + ".orig"
    if not os.path.isfile(orig):
        shutil.copy2(cfg_path, orig)
    with open(orig) as f:
        cfg = json.load(f)
    where, q = None, None
    for name, holder in (("quantization_config", cfg), ("text_config.quantization_config", cfg.get("text_config") or {})):
        c = holder.get("quantization_config")
        if isinstance(c, dict) and any(isinstance(c.get(k), list) for k in KEYS):
            where, q = name, c
            break
    if q is None:
        print(f"[quant_ignore_fix] no quantization_config with {' / '.join(KEYS)} in {orig}", file=sys.stderr)
        return 1
    rec = {"pattern": a.pattern, "where": where, "lists": {}}
    n_removed = 0
    for k in KEYS:
        lst = q.get(k)
        if not isinstance(lst, list):
            continue
        hit = [isinstance(m, str) and pat.fullmatch(m) is not None for m in lst]
        removed = [m for m, h in zip(lst, hit) if h]
        q[k] = [m for m, h in zip(lst, hit) if not h]
        rec["lists"][k] = {"original": len(lst), "removed": len(removed), "kept": len(q[k]), "removed_entries": removed}
        n_removed += len(removed)
    if not n_removed:
        print(f"[quant_ignore_fix] pattern {a.pattern} matches no entry of {where} in {orig}", file=sys.stderr)
        return 1
    tmp = cfg_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, cfg_path)
    rec["config_orig_sha256"], rec["config_sha256"] = sha256(orig), sha256(cfg_path)
    with open(os.path.join(a.model_dir, ".ow_quant_fix.json"), "w") as f:
        json.dump(rec, f, indent=1)
    for k, r in rec["lists"].items():
        print(f"[quant_ignore_fix] {where}.{k}: removed {r['removed']} of {r['original']} entries, kept {r['kept']} "
              f"(pattern {a.pattern})", flush=True)
        for m in r["removed_entries"]:
            print(f"[quant_ignore_fix]   - {m}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
