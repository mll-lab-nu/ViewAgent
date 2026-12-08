"""bf16 copy of an HF checkpoint whose safetensors hold fp32 tensors (the "Ours" start model of Table 7: the main
method's final-RL best_hf is saved in fp32).

    python to_bf16.py <src hf dir> <dst hf dir>

Every tensor is cast with torch's round-to-nearest-even (``Tensor.to(torch.bfloat16)``) -- the same cast
SGLang applies when it loads fp32 weights into its bf16 parameters (``param.data.copy_(w)``), so a server
started on either directory holds identical weights. Key names and the safetensors metadata are kept;
every non-weight file is copied unchanged. The output is re-read and compared tensor by tensor with the
cast source (bit-exact). Writes <dst>/CONVERTED_FROM.json with both sha256 digests.
"""
import hashlib
import json
import os
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(src: str, dst: str) -> None:
    t0 = time.time()
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    tmp = dst + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    weights = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    if weights != ["model.safetensors"]:
        sys.exit(f"expected one model.safetensors in {src}, found {weights}")
    for f in sorted(os.listdir(src)):
        if f not in weights and os.path.isfile(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(tmp, f))
    sp, dp = os.path.join(src, "model.safetensors"), os.path.join(tmp, "model.safetensors")
    out, dtypes, n_params = {}, {}, 0
    with safe_open(sp, framework="pt") as fh:
        meta = fh.metadata() or {"format": "pt"}
        for k in fh.keys():
            t = fh.get_tensor(k)
            dtypes[str(t.dtype)] = dtypes.get(str(t.dtype), 0) + 1
            b = t.to(torch.bfloat16) if t.is_floating_point() else t
            if b.is_floating_point() and not torch.isfinite(b).all():
                sys.exit(f"non-finite values after the cast in {k}")
            out[k] = b.contiguous()
            n_params += t.numel()
    print(f"[to_bf16] read {len(out)} tensors ({n_params / 1e9:.3f} B params, source dtypes {dtypes}) "
          f"in {time.time() - t0:.0f}s", flush=True)
    save_file(out, dp, metadata=meta)
    print(f"[to_bf16] wrote {dp} ({os.path.getsize(dp) / 1e9:.2f} GB) at {time.time() - t0:.0f}s", flush=True)
    bad = 0
    with safe_open(dp, framework="pt") as fh:
        assert sorted(fh.keys()) == sorted(out), "key set differs after the write"
        for k in fh.keys():
            if not torch.equal(fh.get_tensor(k), out[k]):
                bad += 1
                print(f"[to_bf16] MISMATCH {k}", flush=True)
    if bad:
        sys.exit(f"{bad} tensors differ after the write")
    info = {
        "source_dir": os.path.abspath(src), "source_model_sha256": sha256(sp), "source_dtypes": dtypes,
        "model_sha256": sha256(dp), "tensors": len(out), "params": n_params,
        "cast": "torch.Tensor.to(torch.bfloat16) (round to nearest even) on every floating-point tensor; "
                "verified bit-exact against the re-read output",
        "converted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(tmp, "CONVERTED_FROM.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    os.rename(tmp, dst)
    print(f"[to_bf16] done in {time.time() - t0:.0f}s: {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    main(*sys.argv[1:3])
