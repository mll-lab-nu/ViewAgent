# ViewAgent environments

Three corpora, three tasks each, one code path.

| | ScanNet | AI2-THOR | Habitat-GS |
|---|---|---|---|
| world | real indoor scans, Z-up | synthetic rooms (Unity), Y-up | 3D Gaussian Splatting scenes, Y-up |
| renderer | Habitat-Sim on the ScanNet meshes | live AI2-THOR controller | Habitat-GS splat renderer |
| roll | yes | yes | no |
| P2V / V2P | `scannet_p2v`, `scannet_v2p` | `ai2thor_p2v`, `ai2thor_v2p` | `habitat_gs_p2v`, `habitat_gs_v2p` |
| IVP | `scannet_ivp` | `ai2thor_ivp` | `habitat_gs_ivp` |

- **P2V** (Path-to-View): initial view + action sequence, pick the resulting view. Single turn.
- **V2P** (View-to-Path): initial + top-down + target view, pick the action sequence. Single turn.
- **IVP** (Interactive View Planning): fly the camera to an unseen target view over many
  turns and submit its 6-DoF pose. Needs the corpus's render service.

P2V and V2P read pre-rendered images straight from the dataset JSONL and never touch a
renderer.

## Layout

```
envs/
├── __init__.py            ENV_REGISTRY: name -> dotted class path
├── _common/               everything shared; the corpora only add three small pieces
│   ├── base.py            ViewEnv = vagen.envs.GymImageEnv + resize / obs helpers
│   ├── render_env.py      RenderEnv: reads client_url etc., owns a Renderer
│   ├── tool_env.py        ToolEnv: camera-control vocabulary, ACTION SPACE prompt, parse/execute
│   ├── proxy_tool_env.py  ProxyToolEnv: the multi-turn pose-estimation task
│   ├── ivp_env.py         InteractiveViewPlanning: the multi-turn task (one observation protocol)
│   ├── mcq_env.py         McqEnv, Path2View, View2Path
│   ├── manipulator.py     ViewManipulator contract + the shared action-letter vocabulary
│   ├── renderer.py        Renderer contract + RemoteRenderer (HTTP client)
│   ├── prompts.py, parse.py, geometry.py, data.py
│   ├── service/           multipart HTTP transport: FastAPI app, handler base, async clients
│   ├── data_processing/   cross-corpus dataset tools (legacy-corpus conversion, splits)
│   └── tests/
└── <corpus>/
    ├── _common/
    │   ├── manipulator.py     this world's ViewManipulator
    │   ├── renderer.py        this world's Renderer (HTTP client; ScanNet also in-process)
    │   ├── tool_mixin.py      builds the two above + the prose hooks for the prompt
    │   ├── pose_utils.py, scene_list.py, ...
    │   ├── service/           render service handler + entry point
    │   └── data_processing/   scripts that produced the released datasets
    ├── <corpus>_ivp/env.py    class <Corpus>IVP(<Corpus>ToolMixin, InteractiveViewPlanning)
    ├── <corpus>_p2v/env.py    class <Corpus>P2V(Path2View)
    ├── <corpus>_v2p/env.py    class <Corpus>V2P(View2Path)
    ├── scripts/               install_env.sh, download_data.sh, launch_service.sh
    ├── tests/
    └── README.md
```

Inheritance, bottom up: `ViewEnv → RenderEnv → ToolEnv → ProxyToolEnv → InteractiveViewPlanning`.
A corpus contributes a manipulator (coordinate system), a renderer (where pixels come from)
and a mixin with the prose that describes its coordinate system to the model. Its task
modules are one-line subclasses.

## Environment contract

Every env is a `vagen.envs.GymImageEnv`:

```python
env = get_env_cls("ScanNetIVP")(config)
sys_obs        = await env.system_prompt()          # {"obs_str": ...}
obs, info      = await env.reset(seed)              # obs = {"obs_str": "... <image> ...", "multi_modal_input": {"<image>": [PIL, ...]}}
obs, r, done, info = await env.step(response_text)  # 4-tuple; VAGEN's adapter widens it
await env.close()
```

Poses are OpenCV camera-to-world 4x4 matrices; a 6-DoF pose is `[tx, ty, tz, rx, ry, rz]`
with intrinsic XYZ Euler angles in degrees. All three corpora share this convention.

## Registry

```python
from view_agent.envs import ENV_REGISTRY, get_env_cls, hydra_overrides, register_with_vagen

register_with_vagen()            # evaluation: load every env into VAGEN's runtime registry
hydra_overrides()                # training: ["+env_registry.ScanNetIVP=view_agent.envs....", ...]
```

## IVP observation and context policy

Two protocols over the same camera:

- **`<Corpus>IVP` (default)**: the ViewAgent interface the released checkpoints were trained
  on (`_common/ivp_paper.py`), for VAGEN's `concat` harness. Paper-era system prompt; the reset
  turn carries the target, initial and top-down views with their poses, later turns carry
  `format: ok` + the current pose + the new view. Replies `<think>..</think><action>a|b</action>`
  (think optional; `format: action_legacy` or `eval_mode`), terminal `answer(tx,ty,tz,rx,ry,rz)`.
- **`<Corpus>IVPStructured`**: every observation self-contained (target, top-down + pose,
  current view + pose, last result); a turn is a `|`-separated batch of up to
  `max_actions_per_turn` actions or one `submit(...)`; `<answer>` / graphrl / grail formats.
  Paired with `IVPHistoryHarness` (`harness: ivp_history`, `view_agent/harness/`), which
  re-sends `[system, user]` each turn with the history appended. The GRAIL training recipe
  uses it; the continuous-action variants build on it.

P2V and V2P are single-turn and use VAGEN's built-in `no_concat`.

## Try an environment

```bash
conda activate viewagent && source .env                  # VIEWAGENT_ROOT (scripts source .env themselves)
python -m view_agent.envs.scannet.scannet_p2v.env        # no service needed
python -m view_agent.envs.habitat_gs.habitat_gs_ivp.env  # needs the Habitat-GS render service
```

All environments use the default action space (see `ACTION_SPACE.md`); `camera_local_movement: true` selects the
legacy camera-local corpora.

## Check a service renders

`GET /health` only says a process is listening. A service can answer it and still
produce nothing -- workers started in an interpreter without the renderer's
dependencies, a backend that loses its GL context and returns black frames without
raising, a scene root pointing somewhere empty. All three look identical from
outside, and all three fail the same way: every IVP episode errors or scores near
zero while P2V and V2P look fine, because those only ever read stored images.

```bash
python -m view_agent.envs._common.service.check_services            # all corpora
python -m view_agent.envs._common.service.check_services --probes 8 # cover every replica
```

It resets an episode through the environment class -- the same path an evaluation
takes -- and correlates the frame it gets back with the view the dataset stores for
that pose. A service rendering the wrong thing returns a valid PNG that correlates
poorly, so the check is on the picture, not on the status code. Run it after
starting or changing services, and raise `--probes` when a balancer sits in front
of replicas, or a single broken replica shows up much later as an intermittent
failure.

## Render throughput

A render service pins a scene to one worker and keeps it there, so frames for the same
scene are produced one at a time and extra workers past the scene count sit idle. A test
split covering a few dozen scenes therefore caps how many frames one service can render
at once, regardless of `MAX_WORKERS`.

When that cap is the limit -- many models evaluated at once against a small set of scenes --
run several instances on different ports and put `service/balancer.py` in front of them:

```bash
bash view_agent/envs/scannet/scripts/launch_service.sh 32 0,1,2,3 1 8780 86400   # and 8781, 8782
python -m view_agent.envs._common.service.balancer --port 8767 \
    --backends http://127.0.0.1:8780,http://127.0.0.1:8781,http://127.0.0.1:8782
```

Each instance keeps its own scene-to-worker map, so a scene is served as many ways as
there are instances, behind the single port the environments already point at. It also
helps where only a few ports can be published.
