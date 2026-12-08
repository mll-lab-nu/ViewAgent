"""Hindsight demonstrations: the trajectory's own view at turn N-1 becomes the goal and
turn N submits it. ``--bands`` draws K across short/medium/long (the curriculum stage)."""
from view_agent.train.graphrl.sft_gen.hindsight.build import eligible, make_demo, select_episodes  # noqa: F401
# (the builder itself is the module ``build``; import it as a module, its function is build.build)
