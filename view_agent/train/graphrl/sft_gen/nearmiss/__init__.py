"""Near-miss demonstrations: the original target, the prefix cut at the closest turn, then
a submit of the target pose (or of the current pose when it already stood inside the
threshold)."""
from view_agent.train.graphrl.sft_gen.nearmiss.build import cut_point, make_demo  # noqa: F401
# (the builder itself is the module ``build``; import it as a module, its function is build.build)
