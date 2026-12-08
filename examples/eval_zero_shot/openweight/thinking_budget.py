#!/usr/bin/env python3
"""A thinking budget for SGLang counted on the GENERATED tokens only, as a custom logit processor.

    python openweight/thinking_budget.py MODEL_DIR [END_TOKEN]
        prints {"processor": <SGLang to_str()>, "think_end_id": .., "newline_id": ..}; END_TOKEN = the model's
        end-of-thinking token (default </think>; e.g. <channel|> for Gemma 4, [/THINK] for Mistral, <|END_THINKING|>
        for Command A)

Why not SGLang's own Qwen3ThinkingBudgetLogitProcessor: it finds the first <think> and looks for </think> in the prompt
AND the output. Our prompts already contain both (the ReAct format "<think>...</think><action>...</action>" in the
system prompt, and every earlier assistant turn of an IVP episode), so its budget never fires; its token ids are also
hard-coded for the Qwen3 vocabulary. With enable_thinking the chat template ends the prompt inside <think>, so here every
generated token before </think> is thinking: once the output holds `thinking_budget` tokens without a </think>, a
newline and then </think> are forced and the model goes on to write its answer. Models whose template lets the model open
the thinking block itself (Gemma 4 <|channel>thought, Mistral [THINK]) count those opening tokens as thinking too; the
end token is then the model's own (END_TOKEN). Per-request parameters (custom_params):
thinking_budget, think_end_id, newline_id. The server needs --enable-custom-logit-processor.

Run as a script so that dill serializes the class by value (the server cannot import this file).
"""
from __future__ import annotations

import json
import sys

from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor


class OutputThinkingBudget(CustomLogitProcessor):
    # request ids whose thinking is over (no further work per decoding step); cleared when it grows large
    done: dict = {}

    def __call__(self, logits, custom_param_list):
        if not custom_param_list:
            return logits
        done = type(self).done   # (no global name lookups: dill ships this class by value)
        if len(done) > 200_000:
            done.clear()
        for i, p in enumerate(custom_param_list):
            if not p:
                continue
            budget, end_id, nl_id = p.get("thinking_budget"), p.get("think_end_id"), p.get("newline_id")
            if not isinstance(budget, int) or budget < 0 or not isinstance(end_id, int):
                continue
            req = p["__req__"]
            rid = getattr(req, "rid", None)
            if rid is not None and rid in done:
                continue
            out = req.output_ids
            if len(out) < budget:
                if out and out[-1] == end_id and rid is not None:
                    done[rid] = True
                continue
            # past the budget: thinking is over iff </think> came before it or was forced at it (index <= budget + 1)
            if end_id in out[: budget + 2]:
                if rid is not None:
                    done[rid] = True
                continue
            if isinstance(nl_id, int) and (not out or out[-1] != nl_id):
                logits[i, :] = -float("inf")
                logits[i, nl_id] = 0.0
                continue
            logits[i, :] = -float("inf")
            logits[i, end_id] = 0.0
        return logits


if __name__ == "__main__":
    try:  # the tokenizer as the SGLang server loads it (its config classes, e.g. cohere2_moe, and its fixes of
        # transformers 5 tokenizers: plain AutoTokenizer drops the whitespace of Step-3.7's tokenizer)
        from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer
        tok = get_tokenizer(sys.argv[1], trust_remote_code=True)
    except ImportError:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
    end_tok = sys.argv[2] if len(sys.argv) > 2 else "</think>"
    end_id = tok.convert_tokens_to_ids(end_tok)
    if not isinstance(end_id, int) or end_id == tok.unk_token_id or tok.convert_ids_to_tokens(end_id) != end_tok:
        raise SystemExit(f"the tokenizer has no {end_tok} token")
    nl = tok.encode("\n", add_special_tokens=False)
    print(json.dumps({"processor": OutputThinkingBudget.to_str(), "think_end_id": end_id,
                      "newline_id": nl[-1] if len(nl) == 1 else None}))
