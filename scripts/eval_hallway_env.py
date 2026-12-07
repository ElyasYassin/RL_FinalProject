import sys, json
from legocar.deploy import OnnxPolicy
from train.common import run_episodes
pol = OnnxPolicy(sys.argv[1]); out = {}
kw = {"walkers": (2, 2), "walker_speed": (0.18, 0.18)}
if pol.version != 1: kw["obs_version"] = pol.version
for name, extra in (("walkers2", {}), ("walkers2_cart", {"movers": (1, 1)}), ("static", None)):
    k = dict(kw, **extra) if extra is not None else ({"obs_version": pol.version} if pol.version != 1 else {})
    r = run_episodes(pol, 100, "hallway", include_speed=False, env_kwargs=k)
    out[name] = (r["success_rate"], r["collision_rate"], r["timeout_rate"])
print(json.dumps({sys.argv[1].split("/")[-1].split("\\")[-1]: out}))
