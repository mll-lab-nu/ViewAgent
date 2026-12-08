# Action space

The ScanNet, AI2-THOR, and Habitat-GS proxy environments share one action space, the default; it needs no
setting. The legacy camera-local mode of the old corpora is the variant:

```yaml
camera_local_movement: true    # legacy camera-local corpora only
```

The exact world axes differ by corpus, but the agent-facing semantics do not:

- `move_forward` / `move_backward`: move one full translation step along the
  yaw-only heading projected onto the horizontal plane. Pitch and roll do not
  add a vertical component.
- `move_left` / `move_right`: strafe one full step on that horizontal plane,
  perpendicular to the heading.
- `move_up` / `move_down`: move along world-up/world-down (`Z` in ScanNet,
  `Y` in AI2-THOR and Habitat-GS).
- `turn_left` / `turn_right`: yaw about world-up.
- `look_up` / `look_down`: change camera pitch without changing the body
  heading.
- Roll is excluded from the unified navigation set.

The default action space is paired with the datasets that `download_data.sh client` fetches. The manipulator
classes construct in it without arguments (`camera_local_movement=True` selects the legacy mode), and
`camera_local_movement: true` only matches rows of the old camera-local datasets, which are no longer
distributed. Every row declares its action space in its `meta` (the stored fields are listed in
`_common/corpus_schema.py`); proxy environments reject an explicit mode mismatch instead of silently training
against an unreachable target.

Rotation quantization is a separate knob in all three proxy environments:
`is_snap_every_step: true` rounds the environment's controller angles after
pose initialization and each rotation when `is_discrete: true`; setting it to
`false` keeps the resulting angles unsnapped. The runtime action-space prompt
reports the effective setting instead of always printing the old rounding note.

To convert a legacy camera-local corpus to the default action space while preserving its
scene split:

```bash
python -m view_agent.envs._common.data_processing.convert_legacy_corpus \
  --corpus scannet --src-root data/viewagent15k_scannet_open3d \
  --out-root data/viewagent15k_scannet

python -m view_agent.envs._common.data_processing.convert_legacy_corpus \
  --corpus ai2thor --src-root data/viewagent15k_ai2thor \
  --out-root data/viewagent15k_ai2thor --render-backend local --gpu-id 0

python -m view_agent.envs._common.data_processing.convert_legacy_corpus \
  --corpus habitat_gs --src-root data/viewagent15k_habitat_gs \
  --out-root data/viewagent15k_habitat_gs
```

The converter reuses unchanged source images through read-only symlinks and stores
only changed renders in `conversion_cache/`. It rewrites all three task JSONLs
and records counts and provenance in `dataset_manifest.json`.

The generated datasets in this workspace are:

| corpus | directory | train | dev/eval | test |
|---|---|---:|---:|---:|
| ScanNet | `data/viewagent15k_scannet` | 3,188 | 353 | 497 |
| AI2-THOR | `data/viewagent15k_ai2thor` | 1,235 | 255 | 268 |
| Habitat-GS | `data/viewagent15k_habitat_gs` | 1,183 | 204 | 234 |

The ScanNet conversion drops 148 samples containing roll (not part of the shared
action set) and 111 whose newly rendered option fails the image-quality gate.
AI2-THOR drops one newly blank sample. Habitat-GS reuses every target because its
sampled horizontal actions already had body-ground semantics.
