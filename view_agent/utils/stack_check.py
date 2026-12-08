"""The one software stack and the sampling settings of every training run and self-served evaluation.

One fixed version of each package everywhere, and no generation_config defaults inherited from a model: sglang 0.5.13
applies them, and for Qwen2.5-VL that means repetition_penalty 1.05, which breaks the IVP action tags. The full
package lock is requirements/train_stack.lock.txt; the notes are requirements/README.md.

    python -m view_agent.utils.stack_check            # print versions, warn on a mismatch (exit 0)
    python -m view_agent.utils.stack_check --strict   # exit 1 on a mismatch
"""
import argparse
import importlib
import json
import sys

PYTHON = "3.12"
CUDA = "13.0"                                    # torch.version.cuda (cu130 wheels)
PACKAGES = {                                     # distribution name -> pinned version (local "+cu130" ignored)
    "torch": "2.11.0",
    "sglang": "0.5.13",
    "transformers": "5.8.1",
    "verl": "0.9.0",                             # VAGEN/verl submodule, on PYTHONPATH
    "ray": "2.55.1",
    "flash_attn": "2.8.3",
    "deepspeed": "0.20.0",
    "peft": "0.19.1",
    "tokenizers": "0.22.2",
}
SUBMODULES = {"VAGEN": "41df5e7", "VAGEN/verl": "881ed248", "LLaMA-Factory": "cd0fb9a2"}
SGLANG_ATTENTION_BACKEND = "fa3"                 # flashinfer gives rollout/trainer KL ~0.07 on Qwen2.5-VL-7B
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0}   # set on every eval request


def _version(name: str) -> str:
    """installed distribution version without importing it (verl is not pip-installed: import it from PYTHONPATH)."""
    from importlib import metadata
    try:
        return metadata.version(name).split("+")[0]
    except metadata.PackageNotFoundError:
        try:
            return str(getattr(importlib.import_module(name), "__version__", "?")).split("+")[0]
        except Exception as e:                   # noqa: BLE001 -- report, don't crash the launcher
            return f"missing ({type(e).__name__})"


def installed() -> dict:
    out = {"python": ".".join(map(str, sys.version_info[:3]))}
    for name in PACKAGES:
        out[name] = _version(name)
    try:
        import torch
        out["cuda"] = torch.version.cuda
    except Exception:                            # noqa: BLE001
        out["cuda"] = "?"
    return out


def mismatches(found: dict) -> list:
    bad = [f"python {found['python']} != {PYTHON}.x"] if not found["python"].startswith(PYTHON + ".") else []
    bad += [f"{k} {found.get(k)} != {v}" for k, v in PACKAGES.items() if found.get(k) != v]
    if found.get("cuda") != CUDA:
        bad.append(f"cuda {found.get('cuda')} != {CUDA}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--strict", action="store_true", help="exit 1 on any mismatch")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    found = installed()
    bad = mismatches(found)
    if a.json:
        print(json.dumps({"installed": found, "pinned": PACKAGES, "sampling": SAMPLING, "mismatches": bad}))
    else:
        print("[stack_check] " + " ".join(f"{k}={v}" for k, v in found.items()))
        for b in bad:
            print(f"[stack_check] MISMATCH: {b}", file=sys.stderr)
    return 1 if (bad and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
