"""View Graph Distillation (VGD): the paper's self-exploration + graph distillation method.

Reproduces Sec. 4.1 / 5.1 and App. C.1-C.10 of "VLMs Control the View" on the paper-era
protocol: ``ScanNetIVP`` (PaperIVP) + VAGEN's ``concat`` harness +
``<think>..</think><action>a1|a2</action>`` + ``answer(tx,ty,tz,rx,ry,rz)``.

Data flow of one iteration (Algorithm 1)::

    PPO (VAGEN, RecordingScanNetIVP)  -> trajectories/<tag>/*.jsonl + frames/
        | graph_update (background, alongside RL; final pass after RL)
        v
    persistent ViewGraph (graph/graph.json + images/): merge < 0.25 m & < 15 deg,
        edge redirection + (src, dst, actions) dedup, void / std image filters
        | sft_build (path sampling, replay through the env, task reformulation)
        v
    LLaMA-Factory ShareGPT dataset (planning + view-difference estimation + MCQ)
        | LLaMA-Factory full SFT (3 epochs, 20% val, best eval loss)
        v
    next iteration's PPO starts from the SFT model; after K rounds: final PPO.

Modules
  geometry      pose distances (position L2, geodesic rotation, unified view distance)
  images        image quality filters (void fraction, pixel std), resize-to-observation
  trajectories  the episode record schema (one JSON line per episode) + tolerant reader
  record_env    RecordingScanNetIVP: ScanNetIVP that also writes episode records
  graph         ViewGraph (merge / redirect / dedup / filters / persistence / stats)
  sampling      per-scene random-walk path sampling, balanced over path lengths
  replay        replay validity of edges and sampled paths with the env's manipulator
  conversation  exact env-produced multi-turn conversations (system, reset, step text)
  sft_data      task reformulation: planning, view-difference estimation and MCQ,
                success-only conversations; LLaMA-Factory dataset writer
  sft_build     CLI: graph/trajectories -> one iteration's SFT dataset (variant switch)
  graph_update  CLI: ingest trajectories into the persistent graph (``--watch`` = daemon)
  random_collect random-action exploration episodes (random-graph ablation)
  controller    the iterative RL -> graph -> SFT -> ... -> final RL driver
"""
