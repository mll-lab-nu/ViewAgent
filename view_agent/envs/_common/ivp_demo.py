"""Interactive shell for any IVP environment: one key = one env turn = one render.

Shared by the three ``<corpus>_ivp/env.py`` entry points. Images and a JSON trajectory
are saved under ``--save-dir/<seed>_<timestamp>/``. Requires the corpus's render service.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from view_agent.envs._common.geometry import fmt_pose6_deg
from view_agent.envs._common.ivp_env import InteractiveViewPlanning

_SHELL_ALIASES = {
    "left": "turn_left",
    "right": "turn_right",
    "up": "look_up",
    "down": "look_down",
    "arrowleft": "turn_left",
    "arrowright": "turn_right",
    "arrowup": "look_up",
    "arrowdown": "look_down",
    **InteractiveViewPlanning._LEGACY_ACTION_ALIASES,
    **InteractiveViewPlanning._ARROW_ALIASES,
}

_TERMINAL_ARROW_KEYS = {
    "\x1b[D": "turn_left",
    "\x1b[C": "turn_right",
    "\x1b[A": "look_up",
    "\x1b[B": "look_down",
}


def _wrap_action_blob(blob: str, format_name: str) -> str:
    if format_name == "free_think":
        return f"<think>interactive shell</think><answer>{blob}</answer>"
    return f"<answer>{blob}</answer>"


def _shell_command_to_response(command: str, format_name: str) -> tuple[str | None, str]:
    """Translate one viewer key (or one submission) to the model-facing format."""
    command = command.strip()
    if not command:
        return None, "empty command"
    if "<answer>" in command.lower() or "<action>" in command.lower():
        return None, "raw <answer> XML is disabled in interactive viewer mode"

    submit_match = re.fullmatch(r"(?:submit|submit_pose)\s*(?:\(([^()]*)\)|\s+(.+))", command, flags=re.IGNORECASE)
    if submit_match:
        numbers = submit_match.group(1) or submit_match.group(2) or ""
        numbers = ",".join(part for part in re.split(r"[\s,]+", numbers.strip()) if part)
        return _wrap_action_blob(f"submit({numbers})", format_name), ""

    raw = command.lower().strip()
    for glyph, name in InteractiveViewPlanning._ARROW_ALIASES.items():
        raw = raw.replace(glyph, f" {name} ")

    raw_tokens = [token for token in re.split(r"[|,\s]+", raw) if token]
    tokens: list[str] = []
    for token in raw_tokens:
        if re.fullmatch(r"[wasdzx]+", token):
            tokens.extend(token)
        else:
            tokens.append(token)

    normalized: list[str] = []
    allowed = set(InteractiveViewPlanning.NAVIGATION_ACTIONS)
    for token in tokens:
        token = _SHELL_ALIASES.get(token, token)
        if token not in allowed:
            return None, f"unknown shell action: {token!r}"
        normalized.append(token)
    if len(normalized) != 1:
        return None, "interactive viewer mode accepts exactly one navigation key"
    return _wrap_action_blob(normalized[0], format_name), ""


def _read_viewer_key() -> str:
    """Read one key immediately on a TTY; use one line when stdin is piped."""
    if not sys.stdin.isatty():
        return input("\nivp key> ").strip()

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    print("\nivp key> ", end="", flush=True)
    try:
        tty.setraw(fd)
        first = os.read(fd, 1)
        if first == b"\x03":
            raise KeyboardInterrupt
        sequence = first
        if first == b"\x1b":
            for _ in range(2):
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    break
                sequence += os.read(fd, 1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)

    text = sequence.decode("utf-8", errors="replace")
    if text in _TERMINAL_ARROW_KEYS:
        key = _TERMINAL_ARROW_KEYS[text]
    elif text in {"\r", "\n"} or text.lower() == "t":
        key = "submit"
    elif text.lower() == "p":
        key = "pose"
    elif text.lower() == "q":
        key = "quit"
    elif text.lower() == "h" or text == "?":
        key = "help"
    else:
        key = text.lower()
    print(key)
    return key


def _save_demo_state(env: InteractiveViewPlanning, run_dir: Path, turn_records: Sequence[dict[str, Any]]) -> list[Path]:
    """Save newly available images and atomically refresh trajectory.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    references = {
        "target.png": env._episode_images.get("target_view"),
        "top_down.png": env._episode_images.get("top_down_view"),
    }
    for filename, image in references.items():
        path = run_dir / filename
        if image is not None and not path.exists():
            image.save(path)
            saved.append(path)

    frames_json: list[dict[str, Any]] = []
    for index, frame in enumerate(env.exploration_history):
        filename = f"exploration_{index:03d}.png"
        path = run_dir / filename
        if not path.exists():
            frame.image.save(path)
            saved.append(path)
        frames_json.append({
            "index": index,
            "image": filename,
            "incoming_actions": list(frame.incoming_actions or ()),
            "pose_c2w_euler_xyz_deg": list(frame.pose),
        })

    item = env.current_item or {}
    document = {
        "scene_id": item.get("scene_id"),
        "sample_id": item.get("sample_id"),
        "jsonl_index": env.current_index,
        "translation_step_m": env.step_translation,
        "rotation_step_deg": env.step_rotation_deg,
        "frames": frames_json,
        "turns": list(turn_records),
    }
    tmp = run_dir / "trajectory.json.tmp"
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    tmp.replace(run_dir / "trajectory.json")
    return saved


def _demo_parser(*, default_jsonl: str, default_client_url_file: str, scene_label: str) -> argparse.ArgumentParser:
    root = Path(os.environ.get("VIEWAGENT_ROOT", ".")).resolve()
    parser = argparse.ArgumentParser(description=f"Interactively inspect the {scene_label} IVP environment.")
    parser.add_argument("--jsonl", type=Path, default=root / default_jsonl)
    parser.add_argument("--client-url", default="")
    parser.add_argument("--client-url-file", type=Path, default=root / default_client_url_file)
    parser.add_argument("--save-dir", type=Path, default=root / "exps" / "ivp_interactive",
                        help="Base directory; each invocation creates a timestamped run subfolder.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-actions-per-turn", type=int, default=4)
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(512, 512))
    parser.add_argument("--format", choices=("answer", "free_think"), default="answer")
    parser.add_argument("--insecure-tls", action="store_true",
                        help="Accept a self-signed HTTPS certificate from the render service.")
    parser.add_argument("--show-system-prompt", action="store_true")
    parser.add_argument("--extra-config", default="",
                        help='JSON merged into the env config, e.g. \'{"scannet_root": "..."}\'.')
    return parser


def _print_shell_help() -> None:
    print(
        "Viewer controls (one key = one env turn = one render):\n"
        "  W / S         move forward / backward\n"
        "  A / D         strafe left / right\n"
        "  Z / X         move world-up / world-down\n"
        "  Arrow Left/Right   turn left / right\n"
        "  Arrow Up/Down      look up / down\n"
        "  Enter or T    submit a camera pose (then type six numbers)\n"
        "  P             print the current exact camera pose\n"
        "  H or ?        show this help\n"
        "  Q             quit\n"
        "Interactive mode deliberately rejects multi-key batches such as 'wwd' or 'w|left'."
    )


async def _run_interactive_demo(env_cls, args: argparse.Namespace, scene_label: str) -> int:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    run_dir = args.save_dir.expanduser().resolve() / f"seed_{args.seed}_{timestamp}"
    config: dict[str, Any] = {
        "jsonl_path": str(args.jsonl.expanduser().resolve()),
        "image_size": tuple(args.image_size),
        "render_size": tuple(args.image_size),
        "render_backend": "client",
        "format": args.format,
        "max_turns": args.max_turns,
        "max_actions_per_turn": args.max_actions_per_turn,
        "action_only_mode": True,
    }
    if args.client_url:
        config["client_url"] = args.client_url
    else:
        config["client_url_file_path"] = str(args.client_url_file.expanduser().resolve())
    if args.extra_config:
        config.update(json.loads(args.extra_config))
    if args.insecure_tls:
        os.environ["RENDER_TLS_NO_VERIFY"] = "1"

    env: InteractiveViewPlanning | None = None
    turn_records: list[dict[str, Any]] = []
    try:
        env = env_cls(config)
        if args.show_system_prompt:
            print("=" * 80)
            print((await env.system_prompt())["obs_str"])

        obs, info = await env.reset(seed=args.seed)
        saved = _save_demo_state(env, run_dir, turn_records)
        print("=" * 80)
        print(f"{scene_label} IVP | scene={info.get('scene_id')} sample={info.get('sample_id')}")
        print(f"Images and trajectory: {run_dir}")
        print(f"Saved: {', '.join(path.name for path in saved)}")
        print("=" * 80)
        print(obs["obs_str"])
        print()
        _print_shell_help()

        done = False
        while not done:
            try:
                command = _read_viewer_key()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            lowered = command.lower()
            if lowered in {"quit", "exit", "q"}:
                break
            if lowered in {"help", "?"}:
                _print_shell_help()
                continue
            if lowered == "pose":
                print(fmt_pose6_deg(env.current_pose6()))
                continue
            if lowered in {"submit", "t"}:
                try:
                    pose_text = input("submit pose [tx ty tz rx ry rz] (blank cancels)> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not pose_text:
                    print("Submission cancelled.")
                    continue
                command = f"submit {pose_text}"

            response, error = _shell_command_to_response(command, args.format)
            if response is None:
                print(f"Input error: {error}")
                continue

            obs, reward, done, info = await env.step(response)
            turn_records.append({
                "turn": env.current_step,
                "shell_input": command,
                "model_response": response,
                "reward": reward,
                "done": done,
                "success": bool(info.get("success", False)),
                "error": info.get("error"),
            })
            saved = _save_demo_state(env, run_dir, turn_records)
            print("-" * 80)
            print(obs["obs_str"])
            print(f"reward={reward:.3f} done={done} success={info.get('success', False)}")
            if saved:
                print(f"Saved: {', '.join(path.name for path in saved)}")
            print(f"Trajectory: {run_dir / 'trajectory.json'}")
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports infrastructure errors.
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            print("The render endpoint uses a self-signed certificate. Re-run with --insecure-tls "
                  "if you trust that endpoint.", file=sys.stderr)
        print(f"Check that the {scene_label} render service is running and that "
              "--client-url/--client-url-file is correct.", file=sys.stderr)
        return 1
    finally:
        if env is not None:
            await env.close()


def run_ivp_demo(env_cls, *, default_jsonl: str, default_client_url_file: str, scene_label: str,
                 argv: Sequence[str] | None = None) -> int:
    """Entry point used by every ``<corpus>_ivp/env.py`` ``__main__``."""
    parser = _demo_parser(default_jsonl=default_jsonl, default_client_url_file=default_client_url_file,
                          scene_label=scene_label)
    args = parser.parse_args(argv)
    return asyncio.run(_run_interactive_demo(env_cls, args, scene_label))


__all__ = ["run_ivp_demo", "_shell_command_to_response"]
