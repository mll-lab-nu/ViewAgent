# Harnesses

A harness owns the agent/environment loop and decides what the model sees each turn
(VAGEN's `BaseHarness`: `run_episode(client, env)`, messages in, `client.create` out).

| task | harness | why |
|---|---|---|
| P2V, V2P | VAGEN `no_concat` | single turn; nothing to remember |
| IVP (`<Corpus>IVP`, default) | VAGEN `concat` | the ViewAgent interface: one growing conversation, as the released checkpoints were trained |
| IVP (`<Corpus>IVPStructured`) | `ivp_history` (`IVPHistoryHarness`) | fresh `[system, user]` each turn, history in the user message (GRAIL training recipe) |

## `IVPHistoryHarness`

Only for the structured env (`*IVPStructured`); the default IVP env is built for `concat`.

Each turn the model receives exactly two messages:

```
system: env.system_prompt()
user:   TARGET VIEW <image>
        TOP-DOWN REFERENCE <image>  camera pose: [...]
        CURRENT VIEW <image>        camera pose: [...]
        LAST ACTION RESULT / EPISODE STATE
        HISTORY (earlier views and the actions taken from them)
        turn 1 view <image>  camera pose: [...]
        turn 1 action: move_forward|turn_left
        turn 2 view <image>  camera pose: [...]
        turn 2 action: look_up
```

Nothing is concatenated across turns, so one turn is one training row
(`splits_episode_across_rows = True`) and VAGEN budgets it as `no_concat` (the class
subclasses `NoConcatHarness`); pair it with a trajectory-level advantage estimator
(`default_gae`, `trajectory_grpo`). The history lives in the PROMPT region, so bound it
with `history_window` when `data.max_prompt_length` is tight (default: keep every turn).

Config:

```yaml
harness: ivp_history                      # after `import view_agent.harness`, or
harness: view_agent.harness.ivp_harness:IVPHistoryHarness   # import path, no import needed
```

Constructor kwargs come from VAGEN's `build_harness`: `response_len`, `floor`, plus
`history_window`.

## Layout

```
harness/
├── __init__.py            registers `ivp_history` with VAGEN
├── _common/messages.py    build / take apart VAGEN messages with images
├── ivp_harness/history.py IVPHistoryHarness
└── tests/
```
