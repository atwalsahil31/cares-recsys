"""Figure 1: regret of each simulator's chosen policy (full policy set, KuaiRec 300 users), from C_analysis.json."""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(H, "..", "audit_out", "C_analysis.json")))["C4_300"]["simulators"]
names = sorted(D, key=lambda k: D[k]["full_set"]["regret"])
col = lambda k: "tab:green" if "fine-tuned" in k else ("tab:blue" if k.startswith("Trained") else "tab:red")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for i, k in enumerate(names):
    r = D[k]["full_set"]; lo, hi = r["regret_CI"]
    ax.errorbar(r["regret"], i, xerr=[[r["regret"] - lo], [hi - r["regret"]]], fmt="o", color=col(k), ms=3, capsize=2)
ax.set_yticks(range(len(names))); ax.set_yticklabels([n.replace("Trained ", "").replace(" (no IDs, GBT)", "") for n in names])
ax.set_xlabel("regret (real like rate of best policy $-$ chosen)"); ax.axvline(0, c="gray", lw=0.6)
plt.tight_layout(); plt.savefig(os.path.join(H, "..", "paper_b", "figures", "policy_ranking.pdf"))
