"""Opt-in patches of the SGLang server, applied only to the patches that OW_SERVE_PATCHES names.

A model profile switches a patch on with `serve_patches` (openweight_models.yaml, `env: serve` only). The launcher
then exports OW_SERVE_PATCHES to the servers, and the serving env's interpreter wrapper puts this directory on their
PYTHONPATH. Python imports this file at start-up. Without OW_SERVE_PATCHES the directory is not on the path, so
nothing here runs and every other profile is served as before.

Each patch wraps one SGLang function right after SGLang imports the function's module (an import hook). The installed
SGLang files stay as they are.

dsv41_text_think_end
    DeepSeek-V4.1 output parsing for non-streaming chat completions (chat encoding dsv41,
    sglang/srt/entrypoints/openai/serving_deepseek_recipe.py, SGLang 0.5.23).
    - SGLang splits the reasoning from the content only at the native end-of-thinking token (the added token
      "</think>").
    - The ScanNet prompts ask for <think>...</think><action>...</action> as text. In multi-turn IVP episodes the model
      sometimes writes that whole reply inside its thinking: "</think>" comes as ordinary text, no native token
      follows, the content is empty and the episode ends without an action.
    - The patch handles exactly that case. A reply with no native end token, no tool call, empty content and the
      text "</think>" in its reasoning is split at the first "</think>". The text before it is the reasoning; the
      text after it is the content. This is the rule of SGLang's text-level reasoning parsers (qwen3, glm45, ...).
    - Every other reply is returned unchanged, in particular every reply that carries the native token.
"""
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

KNOWN = ("dsv41_text_think_end",)
ACTIVE = os.environ.get("OW_SERVE_PATCHES", "").split()
THINK_END = "</think>"


def _log(msg):
    print(f"[sglang_patches pid {os.getpid()}] {msg}", file=sys.stderr, flush=True)


class _PatchingLoader(importlib.abc.Loader):
    """The module's own loader, then `patch(module)`."""

    def __init__(self, loader, patch):
        self._loader, self._patch = loader, patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._patch(module)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _AfterImport(importlib.abc.MetaPathFinder):
    """Finds `name` with the other finders and patches the module once it has run."""

    def __init__(self, name, patch):
        self.name, self.patch = name, patch

    def find_spec(self, fullname, path, target=None):
        if fullname != self.name:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None:
            spec.loader = _PatchingLoader(spec.loader, self.patch)
        return spec


def _patch_dsv41_text_think_end(mod):
    cls = mod.DeepSeekRecipeChatEncodingAdapter
    if getattr(cls, "_ow_text_think_end", False):
        return
    init, parse = cls.__init__, cls.parse_chat_response
    state = {"split": 0}

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        tok = kwargs.get("tokenizer")
        tid = None
        try:
            tid = tok.convert_tokens_to_ids(THINK_END)
        except Exception as exc:  # noqa: BLE001 -- logged; the patch then stays off for this adapter
            _log(f"dsv41_text_think_end: no id for {THINK_END!r} ({exc!r})")
        ok = isinstance(tid, int) and tid != getattr(tok, "unk_token_id", None)
        self._ow_think_end_id = tid if ok else None
        _log(f"dsv41_text_think_end: {'on' if ok and self._spec == 'dsv41' else 'off'} for chat encoding "
             f"{self._spec!r}, native {THINK_END} id {tid}")

    def parse_chat_response(self, *, request, output_ids, finish_reason):
        reasoning, content, tool_calls, finish = parse(
            self, request=request, output_ids=output_ids, finish_reason=finish_reason)
        tid = getattr(self, "_ow_think_end_id", None)
        if (self._spec != "dsv41" or tid is None or tool_calls or (content or "").strip()
                or not reasoning or THINK_END not in reasoning or tid in output_ids):
            return reasoning, content, tool_calls, finish
        head, tail = reasoning.split(THINK_END, 1)
        state["split"] += 1
        _log(f"dsv41_text_think_end: reply split at a textual {THINK_END} (#{state['split']}, "
             f"{len(output_ids)} output ids, content {len(tail)} chars)")
        return head or None, tail, tool_calls, finish

    cls.__init__ = functools.wraps(init)(__init__)                   # __wrapped__: the original, for checks
    cls.parse_chat_response = functools.wraps(parse)(parse_chat_response)
    cls._ow_text_think_end = True
    _log(f"dsv41_text_think_end: patched {mod.__name__}.{cls.__name__}.parse_chat_response")


_HOOKS = {"dsv41_text_think_end": ("sglang.srt.entrypoints.openai.serving_deepseek_recipe",
                                   _patch_dsv41_text_think_end)}


def _install():
    for name in ACTIVE:
        if name not in _HOOKS:
            _log(f"unknown patch {name!r} in OW_SERVE_PATCHES (known: {', '.join(KNOWN)}); ignored")
            continue
        module, patch = _HOOKS[name]
        if module in sys.modules:   # imported before this file ran: patch in place
            patch(sys.modules[module])
        else:
            sys.meta_path.insert(0, _AfterImport(module, patch))


def _chain_sitecustomize():
    """Run the sitecustomize that this file shadows, if the environment has one."""
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


_chain_sitecustomize()
if ACTIVE:
    _install()
