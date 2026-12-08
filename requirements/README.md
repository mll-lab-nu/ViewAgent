# The training and evaluation stack

Every training run (VGD RL via verl + SGLang, SFT via LLaMA-Factory) and every self-served evaluation uses this
one environment. Do not mix versions; an exception, such as a model that only a newer SGLang can serve, must be
approved and labeled in its results table.

| component | version |
|---|---|
| Python | 3.12.14 |
| CUDA (torch wheels) | 13.0 (cu130) |
| torch / torchvision | 2.11.0 / 0.26.0 |
| sglang / sglang-kernel | 0.5.13 / 0.4.3, attention backend **fa3** |
| transformers / tokenizers | 5.8.1 / 0.22.2 |
| verl | 0.9.0, from the `VAGEN/verl` submodule (881ed248), on PYTHONPATH |
| VAGEN | submodule 41df5e7 |
| LLaMA-Factory | submodule cd0fb9a2 |
| ray | 2.55.1 |
| flash-attn | 2.8.3 |
| deepspeed / peft / accelerate | 0.20.0 / 0.19.1 / 1.14.0 |

Full lock (pip freeze, 294 packages): `train_stack.lock.txt`.

Sampling for every generation request (eval): temperature 0, top_p 1, repetition_penalty 1.0, all set
explicitly. SGLang 0.5.13 fills unset fields from the model's `generation_config.json`; for Qwen2.5-VL that is
repetition_penalty 1.05, which breaks the IVP action tags. Training rollouts get 1.0 from verl.

Check an environment: `python -m view_agent.utils.stack_check [--strict]`. The VGD RL launcher (`rl.sh`) prints this
at the start of every stage; set `STACK_CHECK_STRICT=1` to make a mismatch fatal.

Recreate: `conda create -n viewagent python=3.12.14` (any env name), then
`pip install -r requirements/train_stack.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130`, then
`git submodule update --init VAGEN LLaMA-Factory` (and `git -C VAGEN submodule update --init verl`).

## Security advisories

The lock is frozen to reproduce the paper and is not updated for security fixes, so scanners (e.g. Dependabot)
report known advisories in some of its packages, mostly Pillow, filelock, virtualenv, gradio and starlette. Most
need a crafted image or file, or another user on the same machine; the code only reads its own renders and the
released datasets. Two practical points:

- The render services (starlette/uvicorn) bind all interfaces by default (`HOST=0.0.0.0` in `launch_service.sh`,
  `--host` in the services) so that training nodes can reach them. Run them only on a trusted network or behind a
  firewall, or set `HOST=127.0.0.1` when everything runs on one machine. Do not expose them to the internet.
- If you are not reproducing the paper's numbers exactly, you can upgrade the flagged packages (e.g. Pillow,
  filelock, starlette) in your own environment; `stack_check` will then report the version mismatch.
