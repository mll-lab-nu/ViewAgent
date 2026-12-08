"""Task reformulation: planning conversations (env-produced), view-difference tasks,
success-only planning demos and the LLaMA-Factory dataset layout."""
import json
import random
import re
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from view_agent.train.graphrl.vgd.conversation import ConversationBuilder, EnvFactory, SceneIndex
from view_agent.train.graphrl.vgd.geometry import pos_dist, rot_dist, unified_distance
from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.sft_data import (
    LFDatasetWriter, PlanningConfig, ViewDiffConfig, generate_planning, generate_success_planning, generate_view_diff,
    success_plan_spec,
)

POSE_RE = re.compile(r"\[tx=(-?[\d.]+), ty=(-?[\d.]+), tz=(-?[\d.]+), rx=(-?[\d.]+)°, ry=(-?[\d.]+)°, rz=(-?[\d.]+)°\]")
ANS_RE = re.compile(r"<action>answer\(([^)]*)\)</action>$")


@pytest.fixture(scope="module")
def graph(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    rng = random.Random(11)
    for i in range(40):
        g.add_episode(world.episode(i % len(world.rows), world.random_groups(rng.randint(4, 9), rng)))
    return g


@pytest.fixture(scope="module")
def planning(world, graph, tmp_path_factory):
    scenes = SceneIndex([str(world.jsonl)])
    builder = ConversationBuilder(EnvFactory(), scenes, tmp_path_factory.mktemp("conv"))
    cfg = PlanningConfig(per_scene=6, oversample=4)
    res = generate_planning(graph, scenes, world.replayer, builder, cfg, random.Random(0))
    return res, builder


def test_planning_counts_and_structure(planning, graph):
    res, builder = planning
    per_scene = Counter(c.meta["scene"] for c in res.conversations)
    assert set(per_scene) == set(graph.scenes())
    assert all(v == 6 for v in per_scene.values()), per_scene
    assert res.stats["candidates"] >= res.stats["selected"]
    system = builder.system_prompt()
    for conv in res.conversations:
        m = conv.messages
        K = conv.meta["n_turns"]
        assert 3 <= K <= 5
        assert [x["role"] for x in m] == ["system", "user"] + ["assistant", "user"] * K + ["assistant"]
        assert m[0]["content"] == system
        assert m[1]["content"].count("<image>") == 3 and m[1]["content"].endswith("Step 1/10")
        for k in range(K):
            a, u = m[2 + 2 * k]["content"], m[3 + 2 * k]["content"]
            assert re.fullmatch(r"<think>[^<]+</think><action>[a-z_|]+</action>", a), a
            assert u.startswith("format: ok\nCurrent camera 6-DoF (c2w, Euler XYZ, DEGREES):\n[")
            assert u.endswith(f"<image>\nStep {k + 2}/10")
        assert ANS_RE.search(m[-1]["content"])
        assert len(conv.images) == 3 + K


def test_planning_supervision_matches_graph(planning, graph):
    res, _ = planning
    for conv in res.conversations:
        nodes = conv.meta["nodes"]
        m = conv.messages
        # initial view = start node image, target = end node image, turn views = path nodes
        assert conv.images[1] == str(graph.image_path(nodes[0]))
        assert conv.images[0] == str(graph.image_path(nodes[-1]))
        assert conv.images[3:] == [str(graph.image_path(n)) for n in nodes[1:]]
        # the recorded actions of each edge, one turn per edge
        acts = [re.search(r"<action>(.*)</action>", m[2 + 2 * k]["content"]).group(1).split("|") for k in range(len(nodes) - 1)]
        edge_acts = [list(graph.edges and next(e for e in graph.out_edges(a) if e[1] == b and list(e[2]) == x)[2])
                     for a, b, x in zip(nodes, nodes[1:], acts)]
        assert acts == edge_acts
        # the answer is the reached end pose == the stored end-node pose (exact replay)
        ans = [float(x) for x in ANS_RE.search(m[-1]["content"]).group(1).split(",")]
        assert pos_dist(ans, graph.nodes[nodes[-1]].pose) < 1e-3
        assert rot_dist(ans, graph.nodes[nodes[-1]].pose) < 0.05
        # every turn's printed pose is the node's pose
        for k, n in enumerate(nodes[1:]):
            shown = [float(x) for x in POSE_RE.search(m[3 + 2 * k]["content"]).groups()]
            assert pos_dist(shown, graph.nodes[n].pose) < 1e-3


@pytest.mark.parametrize("mcq", [False, True])
def test_view_difference(world, graph, mcq):
    scenes = SceneIndex([str(world.jsonl)])
    cfg = ViewDiffConfig(per_scene=8)
    convs, stats = generate_view_diff(graph, scenes, cfg, mcq, random.Random(1))
    assert stats["total"] == len(convs) == 8 * len(graph.scenes())
    for scene in graph.scenes():
        lens = Counter(c.meta["path_len"] for c in convs if c.meta["scene"] == scene)
        assert lens == Counter({2: 2, 3: 2, 4: 2, 5: 2}), lens
    for c in convs:
        a, b = c.meta["nodes"]
        d = unified_distance(graph.nodes[a].pose, graph.nodes[b].pose)
        assert c.meta["label"] == f"{d:.1f}"
        assert c.images[:2] == [str(graph.image_path(a)), str(graph.image_path(b))]
        assert c.messages[1]["content"].count("<image>") == 3 == len(c.images)
        ans = re.search(r"answer\(([^)]*)\)", c.messages[2]["content"]).group(1)
        if mcq:
            opts = c.meta["options"]
            assert len(set(opts)) == 4
            assert opts["ABCD".index(ans)] == c.meta["label"]
            for L, o in zip("ABCD", opts):
                assert f"\n{L}. {o}" in c.messages[1]["content"]
        else:
            assert ans == c.meta["label"]


def test_num_actions_label(world, graph):
    scenes = SceneIndex([str(world.jsonl)])
    convs, _ = generate_view_diff(graph, scenes, ViewDiffConfig(per_scene=4, label="num_actions"), False, random.Random(2))
    for c in convs:
        assert c.meta["label"] == str(c.meta["n_actions"])
        assert "how many navigation actions" in c.messages[1]["content"]


def _answer_turn(t, pose=None, actions=()):
    return {"t": t, "response": "<think>verbatim</think><action>answer(1, 2, 3, 4, 5, 6)</action>", "ok": True,
            "actions": list(actions), "error": None, "pose_before": None, "pose_after": pose, "image": None,
            "obs": "[answer] ...", "done": True}


def _success(world, idx, groups, final_moves=(), bad_turns=None):
    rec = world.episode(idx, groups, success=True, bad_turns=bad_turns,
                        responses=[f"<think>verbatim {i}</think><action>{'|'.join(g)}</action>" for i, g in enumerate(groups)])
    rec["turns"].append(_answer_turn(len(groups) + 1, actions=final_moves))
    return rec


def test_success_demos_are_env_rendered_with_the_original_target(world, tmp_path):
    scenes = SceneIndex([str(world.jsonl)])
    builder = ConversationBuilder(EnvFactory(), scenes, tmp_path)
    target = world.rows[0]["gt_answer"]
    plain = _success(world, 0, [("turn_left", "move_forward")])
    folded = _success(world, 0, [("turn_left",)], final_moves=("move_forward",))      # moves inside the answer turn
    folded_seen = _success(world, 0, [("turn_left",)], final_moves=("move_forward",))
    fin = folded_seen["turns"][-1]
    fin["pose_after"] = [float(x) for x in target]
    fin["image"] = world.frame(world.rows[0]["scene_id"], target)                       # the env renders it (unseen)
    with_error = _success(world, 0, [("turn_left",), ("move_forward",)])
    with_error["turns"].insert(1, {"t": 9, "response": "garbage", "ok": False, "actions": [], "error": "parse error",
                                   "pose_before": None, "pose_after": None, "image": None, "obs": "format: error",
                                   "done": False})
    specs = []
    for rec in (plain, folded, with_error, folded_seen):
        spec, why = success_plan_spec(rec)
        assert why == "ok" and spec.target_pose == [float(x) for x in target]
        assert spec.target_image.endswith(world.rows[0]["image_detail"]["target_view"]["path"])
        specs.append(spec)
    assert specs[0].turns == [("turn_left", "move_forward")] and specs[1].final_moves == ("move_forward",)
    assert specs[2].turns == [("turn_left",), ("move_forward",)]                         # the error turn is gone
    assert specs[3].turns == [("turn_left",)] and specs[3].final_moves == ("move_forward",) and specs[3].final_image
    convs = builder.build(specs, tag="succ")
    assert all(c is not None for c in convs)                                            # the env graded each a success
    for c in convs:
        assistant = [m["content"] for m in c.messages if m["role"] == "assistant"]
        assert not any("verbatim" in a for a in assistant)                              # template, not the model's text
        assert c.images[0] == specs[0].target_image                                     # the ORIGINAL target view
        got = [float(x) for x in assistant[-1].split("answer(")[1].split(")")[0].split(",")]
        assert pos_dist(got, target) < 1e-3 and rot_dist(got, target) < 0.01           # submitted at the target
    for c in (convs[1], convs[3]):
        assert "<action>move_forward|answer(" in c.messages[-1]["content"]
        assert sum(m["role"] == "assistant" for m in c.messages) == 2                    # one move turn + the final turn


def test_success_demo_rejections_and_per_scene_cap(world, tmp_path):
    from view_agent.train.graphrl.vgd.images import FilterCache, FilterConfig

    fail = world.episode(0, [("turn_left", "move_forward")], success=False)
    assert success_plan_spec(fail) == (None, "not_successful")
    ok = _success(world, 0, [("turn_left",), ("move_forward",)])
    assert success_plan_spec(ok, FilterCache(FilterConfig(std_threshold=1e9)))[1] == "filtered"   # every frame flat
    broken = _success(world, 0, [("turn_left",), ("move_forward",)])
    broken["turns"][0]["image"] = None                                                  # moved without a frame
    assert success_plan_spec(broken)[1] == "broken_chain"
    scenes = SceneIndex([str(world.jsonl)])
    builder = ConversationBuilder(EnvFactory(), scenes, tmp_path)
    recs = [_success(world, 0, [("turn_left", "move_forward")]) for _ in range(3)]
    recs += [_success(world, 0, [("move_forward", "move_backward", "turn_left"), ("move_forward",)]),
             _success(world, 0, [("turn_left",), ("move_forward",)])]
    res = generate_success_planning(recs + recs[:2], scenes, builder, PlanningConfig(per_scene=2), random.Random(0))
    assert len(res.conversations) == 2 and res.stats["ok"] == 5 and res.stats["selected"] == 2   # duplicates skipped


def test_writer_layout(planning, world, graph, tmp_path):
    res, _ = planning
    scenes = SceneIndex([str(world.jsonl)])
    vd, _ = generate_view_diff(graph, scenes, ViewDiffConfig(per_scene=4), True, random.Random(3))
    w = LFDatasetWriter(tmp_path / "sft")
    for c in res.conversations:
        w.add("vgd_planning", c)
    for c in vd:
        w.add("vgd_view_diff_mcq", c)
    st = w.write()
    info = json.loads((tmp_path / "sft" / "dataset_info.json").read_text())
    assert set(info) == {"vgd_planning", "vgd_view_diff_mcq"}
    assert info["vgd_planning"]["formatting"] == "sharegpt"
    rows = json.loads((tmp_path / "sft" / "vgd_planning.json").read_text())
    assert len(rows) == st["datasets"]["vgd_planning"]
    for r in rows:
        assert set(r) == {"messages", "images"}
        assert sum(m["content"].count("<image>") for m in r["messages"]) == len(r["images"])
        for p in r["images"]:
            with Image.open(tmp_path / "sft" / p) as im:
                assert im.size == (256, 256)
    meta = (tmp_path / "sft" / "vgd_planning.meta.jsonl").read_text().splitlines()
    assert len(meta) == len(rows)


def test_success_only_variant_end_to_end(world, tmp_path):
    """success_only = main recipe on successful episodes only -- graph from
    successes (auxiliary tasks), planning demos = successes with their original targets."""
    from view_agent.train.graphrl.vgd.graph import GraphConfig as GC
    from view_agent.train.graphrl.vgd.graph_update import update_once
    from view_agent.train.graphrl.vgd.sft_build import build_sft_dataset
    from view_agent.train.graphrl.vgd.trajectories import append_record

    traj = tmp_path / "trajectories" / "rl_iter0"
    succ = []
    for idx in range(len(world.rows)):
        for groups in ([("turn_left",), ("move_forward",)], [("move_forward", "move_backward", "turn_left"), ("move_forward",)]):
            rec = _success(world, idx, groups)
            succ.append(rec["episode_uid"])
            append_record(traj / "a.jsonl", rec)
    rng = random.Random(4)
    fails = [world.episode(i % len(world.rows), world.random_groups(5, rng)) for i in range(10)]
    for rec in fails:
        append_record(traj / "b.jsonl", rec)
    groot = tmp_path / "graph_success"
    update_once(groot, [traj], GC(), tag="iter0", success_only=True)
    from view_agent.train.graphrl.vgd.graph import ViewGraph as VG

    g = VG.load(groot)
    assert set(g.episodes) == set(succ)                                         # failures never enter
    cfg = {"variant": "success_only", "data": {"train_jsonl": str(world.jsonl)}, "env": {},
           "distill": {"planning": {"per_scene": 2}, "view_diff": {"per_scene": 2, "min_len": 2, "max_len": 3},
                       "view_diff_mcq": {"per_scene": 2, "min_len": 2, "max_len": 3}}}
    st = build_sft_dataset(cfg, 0, tmp_path / "sft", graph_root=groot, traj_dirs=[traj])
    assert st["datasets"]["vgd_planning"] == 2 * len({r["scene_id"] for r in world.rows})   # capped per scene
    assert st["datasets"].get("vgd_view_diff", 0) > 0 and st["datasets"].get("vgd_view_diff_mcq", 0) > 0
    assert st["planning"]["not_successful"] == len(fails)
    rows = json.loads((tmp_path / "sft" / "vgd_planning.json").read_text())
    targets = {str((world.jsonl.parent / r["image_detail"]["target_view"]["path"]).resolve()) for r in world.rows}
    meta = [json.loads(l) for l in open(tmp_path / "sft" / "vgd_planning.meta.jsonl")]
    assert all(m.get("source") == "success" and m.get("episode") in succ for m in meta)
    assert len(rows) == len(meta) and targets


# ============================================================================ action distance (extension beyond the paper)
from view_agent.train.graphrl.vgd.sft_data import (  # noqa: E402
    ACTION_DIST_QUESTION, ActionDistConfig, action_dist_question, generate_action_dist, label_bin,
    view_diff_system_prompt,
)
from view_agent.train.graphrl.vgd.geometry import exact_match  # noqa: E402

ACT_LIST_RE = re.compile(r"\n\[([a-z_, ]+)\]\nwhat is the unified view distance")

# The user message of a real AI2-THOR P2V test episode (eval dump), verbatim up to the question.
P2V_TEST_HEAD = (
    "Given the initial view <image> and a top-down reference <image>, after you execute the following action sequence "
    "(translation step = 0.5 m; rotation step = 30.0 degrees per step):\nMovement mode = ground_plane_v1: forward/backward "
    "follow the yaw-only heading on the horizontal world XY plane; left/right strafe perpendicular to that heading; up/down "
    "move along world +Z/-Z; look up/down changes pitch only and never changes the direction of a later horizontal move.\n"
    "[turn_left, look_down, move_backward, move_backward, move_left, move_up]\n")


def test_action_dist_question_is_the_p2v_prompt_with_another_question():
    q = action_dist_question(["turn_left", "look_down", "move_backward", "move_backward", "move_left", "move_up"])
    assert q == P2V_TEST_HEAD + "what is the unified view distance between the resulting view and the candidate view <image>?"
    assert q.endswith(ACTION_DIST_QUESTION) and q.count("<image>") == 3
    with pytest.raises(ValueError):
        action_dist_question(["rotate_cw"])                    # not an action of the default action space


def test_label_bins():
    edges = [0, 1, 2, 3, 5]
    assert [label_bin(x, edges) for x in (0.0, 0.1, 0.9, 1.0, 1.9, 2.0, 2.9, 3.0, 5.0, 5.1)] == \
           [None, 0, 0, 1, 1, 2, 2, 3, 3, None]


def _replayed_label(world, graph, conv):
    """The label recomputed from poses: execute the prompt's action list from the initial view's
    pose with the env's camera model, then the unified distance to the candidate's pose."""
    v0, vk = conv.meta["nodes"]
    acts = ACT_LIST_RE.search(conv.messages[1]["content"]).group(1).split(", ")
    reached = world.replayer.end_pose(graph.nodes[v0].pose, [tuple(acts)], scene=conv.meta["scene"])
    return reached, unified_distance(reached, graph.nodes[conv.meta["candidate"]].pose)


@pytest.mark.parametrize("mcq", [False, True])
def test_action_distance(world, graph, mcq):
    scenes = SceneIndex([str(world.jsonl)])
    convs, stats = generate_action_dist(graph, scenes, world.replayer, ActionDistConfig(per_scene=8), mcq, random.Random(5))
    assert stats["total"] == len(convs) == 8 * len(graph.scenes()) and stats["exact_paths"] > 0
    for c in convs:
        v0, vk = c.meta["nodes"]
        X = c.meta["candidate"]
        assert X not in (v0, vk) and 2 <= c.meta["path_len"] <= 5
        # the label is the unified distance between the end node and the candidate (poses)...
        a, b = graph.nodes[vk].pose, graph.nodes[X].pose
        d = unified_distance(a, b)
        assert c.meta["label"] == f"{d:.1f}" and float(c.meta["label"]) > 0
        assert abs(c.meta["dpos"] - pos_dist(a, b)) < 1e-3 and abs(c.meta["drot"] - rot_dist(a, b)) < 1e-2
        # ...which is where the prompt's actions really lead from the initial view (exact replay)
        reached, d_reached = _replayed_label(world, graph, c)
        assert exact_match(reached, graph.nodes[vk].pose)
        assert f"{d_reached:.1f}" == c.meta["label"]
        # the P2V prompt with the action list, exactly 3 images: initial view, top-down, candidate (never vK)
        u = c.messages[1]["content"]
        assert [m["role"] for m in c.messages] == ["system", "user", "assistant"]
        assert c.messages[0]["content"] == view_diff_system_prompt("unified", mcq)
        assert u.startswith("Given the initial view <image> and a top-down reference <image>, after you execute")
        assert f"\n[{', '.join(c.meta['actions'])}]\n" in u
        path = c.meta["path_nodes"]                            # the recorded edges, in order, give the list
        assert path[0] == v0 and path[-1] == vk and len(path) == c.meta["path_len"] + 1
        assert all((s, t, tuple(grp)) in graph.edges for s, t, grp in zip(path, path[1:], c.meta["groups"]))
        assert c.meta["actions"] == [x for grp in c.meta["groups"] for x in grp] and c.meta["n_actions"] == len(c.meta["actions"])
        assert u.count("<image>") == 3 == len(c.images)
        assert c.images == [str(graph.image_path(v0)), scenes[c.meta["scene"]]["topdown_path"], str(graph.image_path(X))]
        assert str(graph.image_path(vk)) not in c.images
        resp = c.messages[2]["content"]
        assert resp.startswith("<think>After executing the actions from the initial view, the camera would be about ")
        ans = ANS_RE.search(resp).group(1)
        if mcq:
            opts = c.meta["options"]
            assert len(set(opts)) == 4 and opts["ABCD".index(ans)] == c.meta["label"] == opts["ABCD".index(c.meta["correct"])]
            assert u.endswith(ACTION_DIST_QUESTION + "\n" + "\n".join(f"{L}. {o}" for L, o in zip("ABCD", opts)))
        else:
            assert ans == c.meta["label"] and u.endswith(ACTION_DIST_QUESTION)


def test_action_distance_bins_balanced(world, graph):
    scenes = SceneIndex([str(world.jsonl)])
    edges = [1, 2, 3, 5]                                       # all three plentiful in the synthetic scenes
    convs, st = generate_action_dist(graph, scenes, world.replayer, ActionDistConfig(per_scene=9, bins=edges), False,
                                     random.Random(6))
    for scene in graph.scenes():
        got = Counter(c.meta["bin"] for c in convs if c.meta["scene"] == scene)
        assert got == Counter({"d[1,2)": 3, "d[2,3)": 3, "d[3,5]": 3}), got
    for c in convs:
        assert label_bin(float(c.meta["label"]), edges) == ["d[1,2)", "d[2,3)", "d[3,5]"].index(c.meta["bin"])
    # default bins: a sparse bin's shortfall is refilled from the others, every sample in its bin
    convs, st = generate_action_dist(graph, scenes, world.replayer, ActionDistConfig(per_scene=8), True, random.Random(6))
    assert len(convs) == 8 * len(graph.scenes()) and st["bin_moved"] == 0
    for c in convs:
        assert label_bin(float(c.meta["label"]), [0, 1, 2, 3, 5]) == ["d[0,1)", "d[1,2)", "d[2,3)", "d[3,5]"].index(c.meta["bin"])
    assert all(st[b] >= 1 for b in ("d[0,1)", "d[1,2)", "d[2,3)", "d[3,5]")), st


def test_action_distance_drops_inexact_paths(world, graph):
    """Merge drift: a node whose stored pose its incoming actions do not reach. Paths through it
    are dropped, so every prompt's action list still takes v0 exactly to vK."""
    import copy

    g = copy.copy(graph)
    g.nodes = {k: copy.copy(v) for k, v in graph.nodes.items()}
    drift = sorted(g.nodes)[::3]
    for nid in drift:
        g.nodes[nid].pose = list(g.nodes[nid].pose[:2]) + [g.nodes[nid].pose[2] + 0.1] + list(g.nodes[nid].pose[3:])
    scenes = SceneIndex([str(world.jsonl)])
    convs, st = generate_action_dist(g, scenes, world.replayer, ActionDistConfig(per_scene=6), False, random.Random(7))
    assert st["dropped_inexact"] > 0 and convs
    for c in convs:
        reached, d_reached = _replayed_label(world, g, c)
        assert exact_match(reached, g.nodes[c.meta["nodes"][1]].pose) and f"{d_reached:.1f}" == c.meta["label"]


def test_action_distance_training_scenes_only(world, graph):
    """A graph scene without training rows (e.g. a dev/test scene) never yields a question."""
    import copy

    g = ViewGraph(None, GraphConfig(copy_images=False))
    rng = random.Random(12)
    for i in range(30):
        rec = world.episode(i % len(world.rows), world.random_groups(rng.randint(4, 8), rng))
        if i % 3 == 0:
            rec = copy.deepcopy(rec)
            rec["scene_id"] = "scene0999_00"                   # not in the training jsonl
        g.add_episode(rec)
    assert "scene0999_00" in g.scenes()
    scenes = SceneIndex([str(world.jsonl)])
    convs, st = generate_action_dist(g, scenes, world.replayer, ActionDistConfig(per_scene=5), True, random.Random(8))
    assert convs and {c.meta["scene"] for c in convs} <= set(scenes.scenes) and st["scenes_not_in_training_rows"] == 1
    only = {world.rows[0]["scene_id"]}
    convs, st = generate_action_dist(g, scenes, world.replayer, ActionDistConfig(per_scene=5), True, random.Random(8),
                                     only_scenes=only)
    assert {c.meta["scene"] for c in convs} == only


def test_action_distance_deterministic_and_think_none(world, graph):
    scenes = SceneIndex([str(world.jsonl)])
    run = lambda seed, **kw: generate_action_dist(graph, scenes, world.replayer, ActionDistConfig(per_scene=6), True,  # noqa: E731
                                                  random.Random(seed), **kw)[0]
    a, b, c = run(9), run(9), run(10)
    assert [(x.messages, x.images) for x in a] == [(x.messages, x.images) for x in b]
    assert [x.images for x in a] != [x.images for x in c]
    for x in run(9, think="none"):
        assert re.fullmatch(r"<action>answer\([ABCD]\)</action>", x.messages[2]["content"])


def _sft_cfg(world, gens):
    return {"variant": "graph", "data": {"train_jsonl": str(world.jsonl)}, "env": {},
            "distill": {"generators": gens, "seed": 3, "planning": {"per_scene": 3, "oversample": 4},
                        "view_diff": {"per_scene": 4}, "view_diff_mcq": {"per_scene": 4},
                        "action_dist": {"per_scene": 4}, "action_dist_mcq": {"per_scene": 4}}}


def test_sft_build_with_action_distance(world, graph, tmp_path):
    """The two datasets reach dataset_info.json and the LLaMA-Factory dataset list; the
    paper-recipe datasets are byte-identical with and without them; unknown names fail."""
    from view_agent.train.graphrl.vgd.launch_sft import lf_config
    from view_agent.train.graphrl.vgd.sft_build import build_sft_dataset

    groot = tmp_path / "graph"
    graph.save(groot)
    paper = ["planning", "view_diff", "view_diff_mcq"]
    st0 = build_sft_dataset(_sft_cfg(world, paper), 0, tmp_path / "paper", graph_root=groot)
    st1 = build_sft_dataset(_sft_cfg(world, paper + ["action_dist", "action_dist_mcq"]), 0, tmp_path / "ext", graph_root=groot)
    n = len(graph.scenes())
    assert "vgd_action_dist" not in st0["datasets"]
    assert st1["datasets"]["vgd_action_dist"] == st1["datasets"]["vgd_action_dist_mcq"] == 4 * n
    info = json.loads((tmp_path / "ext" / "dataset_info.json").read_text())
    assert {"vgd_action_dist", "vgd_action_dist_mcq"} <= set(info)
    lf = lf_config("m", tmp_path / "ext", tmp_path / "out", 16)
    assert set(lf["dataset"].split(",")) == {"vgd_planning", "vgd_view_diff", "vgd_view_diff_mcq", "vgd_action_dist",
                                             "vgd_action_dist_mcq"}
    for name in ("vgd_planning", "vgd_view_diff", "vgd_view_diff_mcq"):
        assert (tmp_path / "paper" / f"{name}.json").read_bytes() == (tmp_path / "ext" / f"{name}.json").read_bytes()
    rows = json.loads((tmp_path / "ext" / "vgd_action_dist_mcq.json").read_text())
    for r in rows:
        assert sum(m["content"].count("<image>") for m in r["messages"]) == len(r["images"]) == 3
    assert st1["action_dist"]["total"] == 4 * n and st1["action_dist_mcq"]["scenes"] == n
    with pytest.raises(ValueError, match="unknown"):
        build_sft_dataset(_sft_cfg(world, ["planning", "action_distance"]), 0, tmp_path / "bad", graph_root=groot)


def test_action_distance_config_is_the_ai2thor_config_plus_generators():
    from view_agent.train.graphrl.vgd.controller import load_config

    configs = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs"
    base = load_config(configs / "ai2thor_main_method.yaml")
    ext = load_config(configs / "ai2thor_action_distance.yaml")
    assert load_config(configs / "base.yaml")["distill"]["generators"] == ["planning", "view_diff", "view_diff_mcq"]
    assert base["distill"]["generators"] == ["planning", "view_diff", "view_diff_mcq"]
    assert ext["distill"]["generators"] == ["planning", "view_diff", "view_diff_mcq", "action_dist", "action_dist_mcq"]
    for t in ("action_dist", "action_dist_mcq"):
        assert ext["distill"][t] == {"min_len": 2, "max_len": 5, "per_scene": 15, "oversample": 5, "bins": [0, 1, 2, 3, 5]}
    strip = lambda c: {**c, "experiment": None, "distill": {k: v for k, v in c["distill"].items()  # noqa: E731
                                                          if k not in ("generators", "action_dist", "action_dist_mcq")}}
    assert strip(base) == strip(ext)
    assert ext["schedule"] == {"iterations": 3, "final_rl": False, "reuse_iteration0_from": None}


# ============================================================================ arrival (extension beyond the paper)
from view_agent.train.graphrl.vgd.conversation import PlanSpec, ResponseStyle  # noqa: E402
from view_agent.train.graphrl.vgd.sft_data import (  # noqa: E402
    ARRIVAL_THINK, ArrivalBuilder, ArrivalConfig, arrival_relation, generate_arrival,
)

ARRIVAL_ANSWER_RE = re.compile(
    r"<think>" + re.escape(ARRIVAL_THINK) + r"</think><action>answer\((-?\d+\.\d{4}), (-?\d+\.\d{4}), (-?\d+\.\d{4}), "
    r"(-?\d+\.\d{2}), (-?\d+\.\d{2}), (-?\d+\.\d{2})\)</action>")
MOVE_RE = re.compile(r"<think>The current view does not match the target view yet\. To get closer, I will [a-z ,]+\.</think>"
                     r"<action>([a-z_|]+)</action>")


def _rel(dp, dr, margin=1e-3):
    return arrival_relation(dp, dr, (0.5, 30.0), margin, (1.0, 60.0))


def test_arrival_relation_threshold_edges():
    """Inclusive thresholds with the env's 1e-6 guard; the margin only moves the position edge of 'submit'."""
    from view_agent.envs._common.geometry import within_tolerance

    assert _rel(0.0, 0.0) == "exact" and _rel(0.0009, 0.49) == "exact"
    assert _rel(0.0, 30.0) == "submit" and _rel(0.0, 30.0 + 1e-6) == "submit"     # one rotation step: inside
    assert _rel(0.0, 30.0 + 1e-5) == "outside"
    assert _rel(0.499, 30.0) == "submit"                                         # tol - margin, inclusive
    assert _rel(0.4995, 0.0) == "boundary" and _rel(0.5, 0.0) == "boundary" and _rel(0.5 + 1e-6, 30.0) == "boundary"
    assert _rel(0.5 + 2e-6, 0.0) == "outside" and _rel(0.5, 30.0 + 2e-6) == "outside"
    assert _rel(1.0, 60.0) == "outside" and _rel(1.0 + 2e-6, 0.0) == "far" and _rel(0.0, 60.0 + 2e-6) == "far"
    # margin 0 = exactly the env's inclusive region
    for dp in (0.0, 0.3, 0.499, 0.5, 0.5 + 1e-6, 0.5 + 2e-6, 0.7):
        for dr in (0.0, 15.0, 30.0, 30.0 + 1e-6, 30.0 + 2e-6, 45.0):
            env_in = within_tolerance(dp, 0.5, inclusive=True) and within_tolerance(dr, 30.0, inclusive=True)
            assert (_rel(dp, dr, 0.0) in ("exact", "submit")) == env_in, (dp, dr)
            assert _rel(dp, dr) in ("exact", "submit", "boundary") if env_in else _rel(dp, dr) in ("outside", "far")


@pytest.fixture(scope="module")
def arrival(world, graph, tmp_path_factory):
    scenes = SceneIndex([str(world.jsonl)])
    builder = ArrivalBuilder(EnvFactory(), scenes, tmp_path_factory.mktemp("arrival"))
    convs, stats = generate_arrival(graph, scenes, world.replayer, builder,
                                    ArrivalConfig(per_scene=6, per_scene_near=4), random.Random(0))
    return convs, stats, scenes


def _walk_poses(world, graph, conv):
    """Poses of the views the replies are written at, by replaying the recorded groups (env camera model)."""
    walk = conv.meta["walk"]
    groups = [tuple(g) for g in conv.meta["groups"]][:conv.meta["n_turns"]]    # a 'near' sample's last edge is the decision
    assert len(groups) == len(walk) - 1
    reached = world.replayer.run(graph.nodes[walk[0]].pose, groups, scene=conv.meta["scene"])
    return [graph.nodes[walk[0]].pose] + reached, reached


def test_arrival_counts_and_structure(arrival, graph):
    convs, stats, _ = arrival
    n = len(graph.scenes())
    assert stats["selected_submit"] == 6 * n and stats["selected_near"] == 4 * n and stats["total"] == len(convs) == 10 * n
    for c in convs:
        m, K = c.messages, c.meta["n_turns"]
        assert 1 <= K <= 8 and c.meta["decision_turn"] == K + 1
        assert [x["role"] for x in m] == ["system", "user"] + ["assistant", "user"] * K + ["assistant"]
        assert m[1]["content"].count("<image>") == 3 and m[1]["content"].endswith("Step 1/10")
        for k in range(K):
            assert MOVE_RE.fullmatch(m[2 + 2 * k]["content"])
            assert m[3 + 2 * k]["content"].endswith(f"<image>\nStep {k + 2}/10")
        assert len(c.images) == 3 + K
        assert c.meta["target"] not in c.meta["walk"]
        assert c.images[0] == str(graph.image_path(c.meta["target"]))                      # the target view
        assert c.images[1] == str(graph.image_path(c.meta["walk"][0]))                      # the initial view
        assert c.images[3:] == [str(graph.image_path(v)) for v in c.meta["walk"][1:]]


def test_arrival_submit_samples(arrival, world, graph):
    """'submit': the decision view lies inside the target's region with the margin (never exact), the reply
    answers the printed current pose, which the scorer's rule accepts; no earlier view was a submit view."""
    convs, _, _ = arrival
    subs = [c for c in convs if c.meta["kind"] == "submit"]
    assert subs
    for c in subs:
        T = graph.nodes[c.meta["target"]].pose
        poses, _ = _walk_poses(world, graph, c)
        assert _rel(pos_dist(poses[-1], T), rot_dist(poses[-1], T)) == "submit" == c.meta["relation"]
        assert all(_rel(pos_dist(q, T), rot_dist(q, T)) not in ("submit", "exact") for q in poses[:-1])
        ans = ARRIVAL_ANSWER_RE.fullmatch(c.messages[-1]["content"])
        assert ans, c.messages[-1]["content"]
        got = [float(x) for x in ans.groups()]
        shown = [float(x) for x in POSE_RE.search(c.messages[-2]["content"]).groups()] if c.meta["n_turns"] else None
        assert shown is not None and got == shown                                          # the current pose, as printed
        assert pos_dist(got, T) <= 0.5 + 1e-6 and rot_dist(got, T) <= 30.0 + 1e-6           # the scorer's rule
        assert c.meta["dpos"] <= 0.5 - 1e-3 + 1e-6 and not exact_match(poses[-1], T)


def test_arrival_near_samples(arrival, world, graph):
    """'near': the decision view is on the position boundary or about one step outside; the reply is the
    recorded edge to the target (planning's move reply), and those actions reach the target exactly."""
    convs, stats, _ = arrival
    nears = [c for c in convs if c.meta["kind"] == "near"]
    assert nears and {c.meta["relation"] for c in nears} <= {"boundary", "outside"}
    for c in nears:
        walk, T = c.meta["walk"], c.meta["target"]
        poses, _ = _walk_poses(world, graph, c)
        last = tuple(c.meta["groups"][-1])
        assert (walk[-1], T, last) in graph.edges                                           # the recorded edge
        reached_T = world.replayer.end_pose(poses[-1], [last], scene=c.meta["scene"])
        assert exact_match(reached_T, graph.nodes[T].pose)
        r = _rel(pos_dist(poses[-1], reached_T), rot_dist(poses[-1], reached_T))
        assert r == c.meta["relation"]
        assert all(_rel(pos_dist(q, reached_T), rot_dist(q, reached_T)) not in ("submit", "exact") for q in poses[:-1])
        mv = MOVE_RE.fullmatch(c.messages[-1]["content"])
        assert mv and tuple(mv.group(1).split("|")) == last
        assert c.messages[-1]["content"] == ResponseStyle().move(last)


def test_arrival_prompt_identical_to_planning(arrival, world, graph, tmp_path):
    """The same walk and target through the planning builder: every message up to the decision is identical;
    a 'submit' differs only in the answer turn's think (planning: an exact match), a 'near' is a prefix of the
    planning demo of the walk that continues to the target."""
    convs, _, scenes = arrival
    planner = ConversationBuilder(EnvFactory(), scenes, tmp_path)
    specs = []
    for c in convs:
        walk, T = c.meta["walk"], c.meta["target"]
        groups = [tuple(g) for g in c.meta["groups"]]
        nodes = walk + ([T] if c.meta["kind"] == "near" else [])
        reached = world.replayer.run(graph.nodes[walk[0]].pose, groups, scene=c.meta["scene"])
        views = [(q, str(graph.image_path(v))) for q, v in zip(reached, nodes[1:])]
        tgt = list(graph.nodes[T].pose) if c.meta["kind"] == "submit" else list(reached[-1])
        specs.append(PlanSpec(scene=c.meta["scene"], init_pose=list(graph.nodes[walk[0]].pose),
                              init_image=str(graph.image_path(walk[0])), turns=groups, views=views,
                              target_pose=tgt, target_image=str(graph.image_path(T))))
    plans = planner.build(specs, tag="cmp")
    planning_answer_think = "The current view matches the target view, so I submit the current camera pose."
    for c, p in zip(convs, plans):
        assert p is not None
        if c.meta["kind"] == "submit":
            assert c.messages[:-1] == p.messages[:-1] and c.images == p.images
            assert c.messages[-1]["content"] == p.messages[-1]["content"].replace(planning_answer_think, ARRIVAL_THINK)
        else:
            assert c.messages == p.messages[:len(c.messages)] and c.images == p.images[:len(c.images)]


def test_arrival_margin(world, graph, tmp_path):
    """Default margin: a view exactly one translation step (0.5 m) from a target is never a 'submit' (the answer
    copies the 4-decimal printed pose and can land 0.0001 m outside); margin 0 admits the whole inclusive region,
    and the env must still grade every emitted answer a success."""
    scenes = SceneIndex([str(world.jsonl)])
    run = lambda m: generate_arrival(graph, scenes, world.replayer, ArrivalBuilder(EnvFactory(), scenes, tmp_path / str(m)),  # noqa: E731
                                     ArrivalConfig(per_scene=12, per_scene_near=6, oversample=20, pos_margin_m=m),
                                     random.Random(1))
    convs, st = run(1e-3)
    assert all(c.meta["dpos"] <= 0.499 + 1e-6 for c in convs if c.meta["kind"] == "submit")
    assert any(c.meta["relation"] == "boundary" for c in convs)                         # boundary views: 'near'
    convs0, st0 = run(0.0)
    assert all(c.meta["relation"] != "boundary" for c in convs0)
    for c in convs0:
        if c.meta["kind"] == "submit":
            got = [float(x) for x in ARRIVAL_ANSWER_RE.fullmatch(c.messages[-1]["content"]).groups()]
            T = graph.nodes[c.meta["target"]].pose
            assert pos_dist(got, T) <= 0.5 + 1e-6 and rot_dist(got, T) <= 30.0 + 1e-6
    with pytest.raises(ValueError):
        run(0.5)


def test_arrival_deterministic_think_none_and_training_scenes(world, graph, tmp_path):
    scenes = SceneIndex([str(world.jsonl)])

    def run(seed, think="template", only=None):
        b = ArrivalBuilder(EnvFactory(), scenes, tmp_path / f"{seed}{think}", style=ResponseStyle(think=think))
        return generate_arrival(graph, scenes, world.replayer, b, ArrivalConfig(per_scene=4, per_scene_near=2),
                                random.Random(seed), only_scenes=only)[0]
    a, b, c = run(3), run(3), run(4)
    assert [(x.messages, x.images) for x in a] == [(x.messages, x.images) for x in b]
    assert [x.images for x in a] != [x.images for x in c]
    for x in run(3, think="none"):
        assert re.fullmatch(r"<action>(answer\([-\d., ]+\)|[a-z_|]+)</action>", x.messages[-1]["content"])
        assert all("<think>" not in m["content"] for m in x.messages if m["role"] == "assistant")
    only = {world.rows[0]["scene_id"]}
    assert {x.meta["scene"] for x in run(3, only=only)} == only


def _arrival_cfg(world, gens, env=None):
    cfg = _sft_cfg(world, gens)
    cfg["env"] = {"config": {"protocol": "paper"}} if env is None else env
    cfg["distill"]["arrival"] = {"per_scene": 3, "per_scene_near": 2}
    return cfg


def test_sft_build_with_arrival(world, graph, tmp_path):
    """Off by default; when named, vgd_arrival reaches dataset_info.json and the LLaMA-Factory dataset list and the
    other datasets stay byte-identical; it needs the env's fixed inclusive tolerance."""
    from view_agent.train.graphrl.vgd.launch_sft import lf_config
    from view_agent.train.graphrl.vgd.sft_build import build_sft_dataset

    groot = tmp_path / "graph"
    graph.save(groot)
    paper = ["planning", "view_diff", "view_diff_mcq"]
    st0 = build_sft_dataset(_arrival_cfg(world, paper), 0, tmp_path / "paper", graph_root=groot)
    st1 = build_sft_dataset(_arrival_cfg(world, paper + ["arrival"]), 0, tmp_path / "ext", graph_root=groot)
    n = len(graph.scenes())
    assert "vgd_arrival" not in st0["datasets"] and "arrival" not in st0
    assert st1["datasets"]["vgd_arrival"] == 5 * n == st1["arrival"]["total"]
    assert st1["arrival"]["tol"] == [0.5, 30.0]
    for name in paper:
        assert (tmp_path / "paper" / f"vgd_{name}.json").read_bytes() == (tmp_path / "ext" / f"vgd_{name}.json").read_bytes()
        assert (tmp_path / "paper" / f"vgd_{name}.meta.jsonl").read_bytes() == (tmp_path / "ext" / f"vgd_{name}.meta.jsonl").read_bytes()
    info = json.loads((tmp_path / "ext" / "dataset_info.json").read_text())
    assert "vgd_arrival" in info and info["vgd_arrival"]["formatting"] == "sharegpt"
    lf = lf_config("m", tmp_path / "ext", tmp_path / "out", 16)
    assert set(lf["dataset"].split(",")) == {"vgd_planning", "vgd_view_diff", "vgd_view_diff_mcq", "vgd_arrival"}
    rows = json.loads((tmp_path / "ext" / "vgd_arrival.json").read_text())
    for r in rows:
        assert sum(m["content"].count("<image>") for m in r["messages"]) == len(r["images"])
    with pytest.raises(ValueError, match="inclusive"):            # the env's default tolerance depends on the path length
        build_sft_dataset(_arrival_cfg(world, ["arrival"], env={}), 0, tmp_path / "bad", graph_root=groot)
    # the env's success_slack widens the region the samples are judged against, exactly as it widens the scorer's
    st2 = build_sft_dataset(_arrival_cfg(world, ["arrival"], env={"config": {"protocol": "paper",
                                                                            "success_slack": [0.001, 0.01]}}),
                            0, tmp_path / "slack", graph_root=groot)
    assert st2["arrival"]["tol"] == pytest.approx([0.501, 30.01]) and st2["arrival"]["success_slack"] == [0.001, 0.01]
    assert st1["arrival"]["success_slack"] == [0.0, 0.0]


def test_arrival_off_in_every_existing_config_and_the_arrival_config():
    """No existing experiment config names the generator; scannet_arrival.yaml is scannet_main_method_local.yaml
    plus the generator, its parameters and its own experiment name."""
    from view_agent.train.graphrl.vgd.controller import load_config

    configs = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs"
    for f in sorted(configs.glob("*.yaml")):
        if f.name.startswith("scannet_arrival"):
            continue
        cfg = load_config(f)
        assert "arrival" not in (cfg.get("distill") or {}).get("generators", []), f.name
        assert "arrival" not in (cfg.get("distill") or {}), f.name
    base = load_config(configs / "scannet_main_method_local.yaml")
    ext = load_config(configs / "scannet_arrival.yaml")
    assert ext["distill"]["generators"] == base["distill"]["generators"] + ["arrival"]
    assert set(ext["distill"]["arrival"]) <= set(ArrivalConfig.__dataclass_fields__)
    strip = lambda c: {**c, "experiment": {k: v for k, v in c["experiment"].items() if k != "name"},  # noqa: E731
                       "distill": {k: v for k, v in c["distill"].items() if k not in ("generators", "arrival")}}
    assert strip(base) == strip(ext)
    assert ext["experiment"]["name"] != base["experiment"]["name"]


def test_arrival_spread_over_decision_turns():
    """Equal quotas over the keys present, keys in a random order (fewer items than keys: every key equally
    likely over many scenes), shortfalls refilled; chosen + spares = every item once."""
    from view_agent.train.graphrl.vgd.sft_data import _spread

    pools = {2: list(range(100)), 3: list(range(100, 130)), 9: [200]}
    chosen, spare = _spread(pools, 6, random.Random(0))
    assert len(chosen) == 6 and sorted(chosen + spare) == sorted(x for v in pools.values() for x in v)
    assert sum(x == 200 for x in chosen) == 1 and sum(100 <= x < 130 for x in chosen) == 2   # quotas 2/2/2, refill
    first = Counter()
    for seed in range(600):
        c, _ = _spread({k: [k] * 5 for k in range(2, 10)}, 2, random.Random(seed))
        first.update(c)
    assert all(abs(v / 1200 - 1 / 8) < 0.04 for v in first.values()) and len(first) == 8


def test_success_slack_configs():
    """success_slack is set only by the two configs of the rounding-tolerant variant: scannet_final_rl_slack.yaml is
    scannet_main_method.yaml's final RL alone (no rounds) with the slack; scannet_arrival_slack.yaml is the arrival
    config with the slack, the literal inclusive region (margin 0) and no final RL."""
    from view_agent.train.graphrl.vgd.controller import load_config

    configs = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs"
    slack = {"scannet_final_rl_slack.yaml", "scannet_arrival_slack.yaml", "scannet_arrival_slack_paired.yaml"}
    for f in sorted(configs.glob("*.yaml")):
        env_cfg = (load_config(f).get("env") or {}).get("config") or {}
        assert ("success_slack" in env_cfg) == (f.name in slack), f.name
    main, fin = load_config(configs / "scannet_main_method.yaml"), load_config(configs / "scannet_final_rl_slack.yaml")
    assert fin["schedule"] == {**main["schedule"], "iterations": 0, "final_rl": True}
    assert fin["env"]["config"] == {**main["env"]["config"], "success_slack": [0.001, 0.01]}
    drop = lambda c, *ks: {k: v for k, v in c.items() if k not in ks}  # noqa: E731
    assert drop(fin, "experiment", "schedule", "env") == drop(main, "experiment", "schedule", "env")
    arr, sl = load_config(configs / "scannet_arrival.yaml"), load_config(configs / "scannet_arrival_slack.yaml")
    assert sl["env"]["config"] == fin["env"]["config"] and sl["schedule"]["final_rl"] is False
    assert sl["distill"]["arrival"] == {**arr["distill"]["arrival"], "pos_margin_m": 0.0}
    assert drop(sl, "experiment", "schedule", "env", "distill") == drop(arr, "experiment", "schedule", "env", "distill")
    assert drop(sl["distill"], "arrival") == drop(arr["distill"], "arrival")


# ---------------------------------------------------------------------------- arrival recipe v2
from collections import defaultdict  # noqa: E402

from view_agent.train.graphrl.vgd.geometry import exact_match as _exact  # noqa: E402

V2 = dict(recipe="v2", pairs_per_scene=6, keep_from_turn=4, keep_max_hops=3, oversample=20)


@pytest.fixture(scope="module")
def arrival_v2(world, graph, tmp_path_factory):
    scenes = SceneIndex([str(world.jsonl)])
    builder = ArrivalBuilder(EnvFactory(), scenes, tmp_path_factory.mktemp("arrival_v2"))
    cfg = ArrivalConfig(**V2)
    convs, stats = generate_arrival(graph, scenes, world.replayer, builder, cfg, random.Random(0))
    return convs, stats, scenes, cfg


def _hops(graph, src, reverse=False):
    adj = defaultdict(list)
    for a, b, _ in graph.edges:
        adj[b if reverse else a].append(a if reverse else b)
    dist, frontier = {src: 0}, [src]
    while frontier:
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    return dist


def test_arrival_v2_balance_and_structure(arrival_v2, graph):
    """Every decision turn has as many move rows as submit rows (P(submit | turn) = 1/2); move rows are 'near'
    below keep_from_turn and 'keep' from it on; the rows are planning conversations up to the decision."""
    convs, stats, _, cfg = arrival_v2
    by_turn = defaultdict(Counter)
    for c in convs:
        m, K = c.messages, c.meta["n_turns"]
        by_turn[c.meta["decision_turn"]][c.meta["kind"]] += 1
        assert c.meta["decision_turn"] == K + 1 and 1 <= K <= 8
        assert [x["role"] for x in m] == ["system", "user"] + ["assistant", "user"] * K + ["assistant"]
        for k in range(K):
            assert MOVE_RE.fullmatch(m[2 + 2 * k]["content"])
            assert m[3 + 2 * k]["content"].endswith(f"<image>\nStep {k + 2}/10")
        assert c.images[0] == str(graph.image_path(c.meta["target"])) and c.meta["target"] not in c.meta["walk"]
        assert c.images[1] == str(graph.image_path(c.meta["walk"][0]))
        assert c.images[3:] == [str(graph.image_path(v)) for v in c.meta["walk"][1:]] and len(c.images) == 3 + K
    n = len(graph.scenes())
    assert stats["selected_pairs"] == stats["selected_submit"] == stats["selected_move"] > n
    assert len(convs) == stats["total"] == 2 * stats["selected_pairs"]
    for t, c in by_turn.items():
        assert c["submit"] == c["near"] + c["keep"] > 0, (t, c)
        assert c["keep"] == 0 if t < cfg.keep_from_turn else c["near"] == 0, (t, c)
    assert min(by_turn) < cfg.keep_from_turn <= max(by_turn)


def test_arrival_v2_keep_samples(arrival_v2, world, graph):
    """'keep': the decision view is outside the target's region (no earlier view inside it), at any graph distance;
    the reply is the edge to the next node of a shortest graph path to the target, which the replay reaches exactly."""
    convs, _, _, cfg = arrival_v2
    keeps = [c for c in convs if c.meta["kind"] == "keep"]
    assert keeps
    for c in keeps:
        walk, T, N = c.meta["walk"], c.meta["target"], c.meta["next"]
        poses, _ = _walk_poses(world, graph, c)
        tp = graph.nodes[T].pose
        r = _rel(pos_dist(poses[-1], tp), rot_dist(poses[-1], tp), cfg.pos_margin_m)
        assert r in ("outside", "far") and r == c.meta["relation"]
        assert all(_rel(pos_dist(q, tp), rot_dist(q, tp), cfg.pos_margin_m) not in ("submit", "exact") for q in poses[:-1])
        last = tuple(c.meta["groups"][-1])
        assert (walk[-1], N, last) in graph.edges
        h = _hops(graph, walk[-1])[T]
        assert h == c.meta["hops"] >= 1 and _hops(graph, T, reverse=True)[N] == h - 1      # a shortest-path edge
        assert _exact(world.replayer.end_pose(poses[-1], [last], scene=c.meta["scene"]), graph.nodes[N].pose)
        assert c.messages[-1]["content"] == ResponseStyle().move(last)
    assert max(c.meta["hops"] for c in keeps) >= 2                                         # not only near misses


def test_arrival_v2_rows_are_planning_prefixes(arrival_v2, world, graph, tmp_path):
    """Through the planning builder (target T, the walk and the decision edge): a 'keep' or 'near' row is a prefix of
    that planning demo, a 'submit' row differs from the demo ending at its decision view only in the answer's think."""
    convs, _, scenes, _ = arrival_v2
    planner = ConversationBuilder(EnvFactory(), scenes, tmp_path)
    specs = []
    for c in convs:
        walk, T = c.meta["walk"], c.meta["target"]
        groups = [tuple(g) for g in c.meta["groups"]]
        nodes = walk + ([] if c.meta["kind"] == "submit" else [c.meta.get("next", T)])
        reached = world.replayer.run(graph.nodes[walk[0]].pose, groups, scene=c.meta["scene"])
        views = [(q, str(graph.image_path(v))) for q, v in zip(reached, nodes[1:])]
        tgt = list(reached[-1]) if c.meta["kind"] == "near" else list(graph.nodes[T].pose)
        specs.append(PlanSpec(scene=c.meta["scene"], init_pose=list(graph.nodes[walk[0]].pose),
                              init_image=str(graph.image_path(walk[0])), turns=groups, views=views,
                              target_pose=tgt, target_image=str(graph.image_path(T))))
    planning_answer_think = "The current view matches the target view, so I submit the current camera pose."
    for c, p in zip(convs, planner.build(specs, tag="cmp_v2")):
        assert p is not None
        if c.meta["kind"] == "submit":
            assert c.messages[:-1] == p.messages[:-1] and c.images == p.images
            assert c.messages[-1]["content"] == p.messages[-1]["content"].replace(planning_answer_think, ARRIVAL_THINK)
        else:
            assert c.messages == p.messages[:len(c.messages)] and c.images == p.images[:len(c.images)]


def test_arrival_recipe_key(world, graph, tmp_path):
    """recipe v1 is the default and ignores the v2 keys (the first fork's rows stay reproducible); v2 is
    deterministic per seed; an unknown recipe or bad v2 values fail."""
    scenes = SceneIndex([str(world.jsonl)])

    def run(i, **kw):
        b = ArrivalBuilder(EnvFactory(), scenes, tmp_path / str(i))
        return generate_arrival(graph, scenes, world.replayer, b, ArrivalConfig(per_scene=3, per_scene_near=2, **kw),
                                random.Random(5))[0]
    assert ArrivalConfig().recipe == "v1"
    a, b = run(0), run(1, recipe="v1", pairs_per_scene=9, keep_from_turn=3, keep_max_hops=1)
    assert [(x.messages, x.images, x.meta) for x in a] == [(x.messages, x.images, x.meta) for x in b]
    c, d = run(2, recipe="v2", pairs_per_scene=3), run(3, recipe="v2", pairs_per_scene=3)
    assert [(x.messages, x.images) for x in c] == [(x.messages, x.images) for x in d]
    assert {x.meta["kind"] for x in c} <= {"submit", "near", "keep"} and [x.messages for x in c] != [x.messages for x in a]
    for bad in (dict(recipe="v3"), dict(recipe="v2", pairs_per_scene=0), dict(recipe="v2", keep_max_hops=0),
                dict(recipe="v2", keep_from_turn=1)):
        with pytest.raises(ValueError):
            run(9, **bad)


def test_sft_build_with_arrival_v2(world, graph, tmp_path):
    """sft_build passes the recipe through: the paper datasets stay byte-identical, the arrival rows are pairs."""
    from view_agent.train.graphrl.vgd.sft_build import build_sft_dataset

    groot = tmp_path / "graph"
    graph.save(groot)
    paper = ["planning", "view_diff", "view_diff_mcq"]
    st0 = build_sft_dataset(_arrival_cfg(world, paper), 0, tmp_path / "paper", graph_root=groot)
    cfg = _arrival_cfg(world, paper + ["arrival"])
    cfg["distill"]["arrival"] = {"recipe": "v2", "pairs_per_scene": 3, "keep_from_turn": 4}
    st1 = build_sft_dataset(cfg, 0, tmp_path / "v2", graph_root=groot)
    assert st0["datasets"]["vgd_planning"] == st1["datasets"]["vgd_planning"]
    for name in paper:
        assert (tmp_path / "paper" / f"vgd_{name}.json").read_bytes() == (tmp_path / "v2" / f"vgd_{name}.json").read_bytes()
    assert st1["arrival"]["config"]["recipe"] == "v2" and st1["datasets"]["vgd_arrival"] == 2 * st1["arrival"]["selected_pairs"]
    metas = [json.loads(x) for x in (tmp_path / "v2" / "vgd_arrival.meta.jsonl").read_text().splitlines() if x.strip()]
    per = defaultdict(Counter)
    for m in metas:
        per[m["decision_turn"]]["submit" if m["kind"] == "submit" else "move"] += 1
    assert all(c["submit"] == c["move"] for c in per.values())


def test_arrival_slack_paired_config():
    """scannet_arrival_slack_paired.yaml = scannet_arrival_slack.yaml + the keys of recipe v2 + its name."""
    from view_agent.train.graphrl.vgd.controller import load_config

    configs = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs"
    v1, v2 = load_config(configs / "scannet_arrival_slack.yaml"), load_config(configs / "scannet_arrival_slack_paired.yaml")
    assert v2["distill"]["arrival"] == {**v1["distill"]["arrival"], "recipe": "v2", "pairs_per_scene": 4,
                                        "keep_from_turn": 6, "keep_max_hops": 4}
    assert set(v2["distill"]["arrival"]) <= set(ArrivalConfig.__dataclass_fields__)
    drop = lambda c, *ks: {k: v for k, v in c.items() if k not in ks}  # noqa: E731
    assert drop(v2, "experiment", "distill") == drop(v1, "experiment", "distill")
    assert drop(v2["distill"], "arrival") == drop(v1["distill"], "arrival")
    assert v2["experiment"]["name"] != v1["experiment"]["name"]
