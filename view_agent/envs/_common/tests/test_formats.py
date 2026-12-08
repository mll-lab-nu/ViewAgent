"""Response formats: answer (eval) and free_think (train)."""
import pytest

from view_agent.envs._common.parse import FormatRegistry, get_format_instruction, parse_actions, parse_no_tool_action_str


def test_answer_format_ignores_visible_reasoning_and_reads_answer():
    r = FormatRegistry.parse("answer", "Let me think... the door is left.\n<answer>turn_left|move_forward</answer>")
    assert r["ok"] and r["format_correct"] and r["answer"] == "turn_left|move_forward"
    ok, actions = parse_actions(r["answer"])
    assert ok and [a.name for a in actions] == ["turn_left", "move_forward"]


def test_answer_format_rejects_missing_tag():
    r = FormatRegistry.parse("answer", "turn_left|move_forward")
    assert not r["ok"] and r["answer"] == ""


def test_action_tag_is_no_longer_the_protocol():
    r = FormatRegistry.parse("answer", "<action>turn_left</action>")
    assert not r["format_correct"]


def test_free_think_strict_and_salvage():
    good = "<think>the target is to the right</think><answer>turn_right</answer>"
    r = FormatRegistry.parse("free_think", good)
    assert r["ok"] and r["format_correct"] and r["reasoning"] == "the target is to the right" and r["answer"] == "turn_right"
    sloppy = "I think right.\n<answer>turn_right</answer>"
    r = FormatRegistry.parse("free_think", sloppy)
    assert r["ok"] and not r["format_correct"] and r["answer"] == "turn_right"
    with pytest.raises(ValueError, match="Unknown format"):
        get_format_instruction("perception_reasoning")       # replaced by "graphrl" (2026-09-21)
    assert "<perception>" in get_format_instruction("graphrl", action_example="X")


def test_mcq_answer_is_a_single_letter_any_case():
    assert parse_no_tool_action_str("<answer>B</answer>", "answer") == (True, "B")
    assert parse_no_tool_action_str("<answer> c </answer>", "answer") == (True, "C")
    assert parse_no_tool_action_str("<answer>answer(B)</answer>", "answer") == (True, "B")   # pre-2026-09 spelling
    assert parse_no_tool_action_str("<answer>B|move_forward</answer>", "answer") == (False, "")
    assert parse_no_tool_action_str("<answer>BC</answer>", "answer") == (False, "")
    assert parse_no_tool_action_str("<answer>Option B</answer>", "answer") == (False, "")
    assert parse_no_tool_action_str("<think>y</think><answer>c</answer>", "free_think") == (True, "C")


def test_old_format_names_point_to_new_ones():
    with pytest.raises(ValueError, match="renamed"):
        get_format_instruction("no_think")
    # eval_mode is the ViewAgent (paper-era) evaluation format again: <think> optional, <action> required.
    assert "<action>X</action>" in get_format_instruction("eval_mode", action_example="X")
    assert "<answer>C</answer>" in get_format_instruction("answer", action_example="C")
    assert "<think>...</think><answer>X</answer>" in get_format_instruction("free_think", action_example="X")
    # Same shape: the evaluation instruction is just the format line (no "optional"),
    # training requires the think for format credit.
    assert "action_1|action_2|..." in get_format_instruction("answer")
    assert "optional" not in get_format_instruction("answer")
    assert "is required: reason briefly" in get_format_instruction("free_think")
