"""The MindCube eval table (view_agent.eval.paper_table_mindcube, eval_data_parallel.sh's PAPER_TABLE_MODULE for MindCube)."""
from __future__ import annotations

import json

import pytest

from view_agent.eval import paper_table_mindcube as pt


def _ep(rid, seed, success, info):
    return {"rollout_id": rid, "seed": seed, "success": success, "per_turn": [{"turn": 1, "info": info}]}


def test_accuracy_by_setting(tmp_path):
    d = tmp_path / "rollouts" / "tag_mindcube_test"
    d.mkdir(parents=True)
    episodes = [
        _ep("r1", 0, True, {"setting": "among", "id": "among_g1_q0"}),
        _ep("r2", 1, False, {"setting": "among", "id": "among_g1_q1"}),
        _ep("r3", 2, True, {"id": "around_g2_q0"}),                       # no setting key: the id prefix
        _ep("r4", 3, True, {"setting": "rotation", "id": "rotation_g3_q0"}),
        _ep("r5", 3, False, {"setting": "rotation", "id": "rotation_g3_q0"}),  # resumed duplicate of seed 3: dropped
        _ep("r6", 4, False, {"id": "other_q0"}),                         # unknown setting: All only
    ]
    (d / "summary.json").write_text(json.dumps({"episodes": episodes}))
    rows = pt.collect(tmp_path / "rollouts")
    assert len(rows) == 1
    r = rows[0]
    assert r["task"] == "mindcube_test" and r["n"] == 5
    assert r["n_by_setting"] == {"among": 2, "around": 1, "rotation": 1}
    assert r["default"]["all"] == pytest.approx(3 / 5)
    assert r["default"]["among"] == pytest.approx(0.5)
    assert r["default"]["around"] == 1.0 and r["default"]["rotation"] == 1.0
    table = pt.render(rows)
    assert "| mindcube_test | 5 | 50.0 | 100.0 | 100.0 | 60.0 | 2 / 1 / 1 |" in table
    out = tmp_path / "t.json"
    assert pt.main([str(tmp_path / "rollouts"), "--json", str(out)]) == 0
    assert json.loads(out.read_text())[0]["n"] == 5


def test_no_crash_on_an_empty_dump(tmp_path):
    d = tmp_path / "tag_mindcube_test"
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"episodes": []}))
    rows = pt.collect(tmp_path)
    assert rows[0]["n"] == 0 and rows[0]["default"]["all"] is None
    assert "| mindcube_test | 0 | - | - | - | - | 0 / 0 / 0 |" in pt.render(rows)
