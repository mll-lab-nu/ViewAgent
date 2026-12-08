"""Graph demonstrations: goals are views other trajectories reached (a prompt's or a
scene's union view graph); the prefix passed within two steps of them and submits the goal
pose without moving."""
from view_agent.train.graphrl.sft_gen.graph.build import enumerate_candidates, select, annotate_plan  # noqa: F401
# (the builder itself is the module ``build``; import it as a module, its function is build.build)
