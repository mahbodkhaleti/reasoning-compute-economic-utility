"""Surplus loss at 768 tokens (saved letters, eBay) under two aggregations, to answer the Table 8 comment.
pooled: sum of dollars lost / sum of calculator dollars (the existing Table 8 'Loss', from econ_surplus_pct.py).
per_decision: mean over decisions of (calculator surplus - model surplus) / calculator surplus.
Also the pooled loss and the share of dollars lost by product, and per-decision loss relative to the menu
maximum (1 - q), which is the scale of Table 1. Same surplus definition as econ_surplus_pct.py.
Writes results/followup/econ_loss_measures.json."""
import sys, json, numpy as np
sys.path.insert(0, "/tmp/www2027/analysis/rev25")
from r_common import *  # noqa
R = {}
z7 = tf[tf.budget == 768]
prods = sorted({S[i]["product"] for i in z7.scenario_id})
for m in MODELS:
    z = z7[z7.model == m]
    ids = list(z.scenario_id)
    sm = np.array([HELD[i][float(b)]["test_p"] * (S[i]["v"] - float(b)) for i, b in zip(ids, z.chosen_bid)])
    sc = np.array([HELD[i][float(S[i]["calc"])]["test_p"] * (S[i]["v"] - float(S[i]["calc"])) for i in ids])
    smax = np.array([max(HELD[i][float(b)]["test_p"] * (S[i]["v"] - float(b)) for b in S[i]["bids"]) for i in ids])
    pr = np.array([S[i]["product"] for i in ids])
    loss = sc - sm
    ok = sc > 0
    r = dict(n=len(ids), n_sc_nonpositive=int((~ok).sum()),
             pooled_pct=float(loss.sum() / sc.sum()),
             per_decision_pct=float(np.mean(loss[ok] / sc[ok])),
             per_decision_vs_menu_max_pct=float(np.mean((smax - sm) / smax)),
             calc_vs_menu_max_pct=float(np.mean((smax - sc) / smax)),
             loss_per_1000=float(1000 * loss.mean()),
             by_product={})
    for p in prods:
        k = pr == p
        r["by_product"][p] = dict(n=int(k.sum()), pooled_pct=float(loss[k].sum() / sc[k].sum()),
                                  share_of_dollars_lost=float(loss[k].sum() / loss.sum()),
                                  share_of_calc_dollars=float(sc[k].sum() / sc.sum()),
                                  per_decision_pct=float(np.mean(loss[k & ok] / sc[k & ok])))
    R[m] = r
json.dump(R, open("/tmp/www2027/results/followup/econ_loss_measures.json", "w"), indent=1)
for m, r in R.items():
    print(f"{LAB[m]:12s} pooled {100*r['pooled_pct']:5.1f}  per-dec {100*r['per_decision_pct']:5.1f}  vs-max {100*r['per_decision_vs_menu_max_pct']:5.1f}"
          f"  calc-vs-max {100*r['calc_vs_menu_max_pct']:4.1f}  $/dec {r['loss_per_1000']/1000:6.1f}  nonpos {r['n_sc_nonpositive']}")
    for p, b in r["by_product"].items():
        print(f"    {p:12s} n={b['n']:3d} pooled {100*b['pooled_pct']:5.1f}  share$lost {100*b['share_of_dollars_lost']:5.1f}  share$calc {100*b['share_of_calc_dollars']:5.1f}  per-dec {100*b['per_decision_pct']:5.1f}")
