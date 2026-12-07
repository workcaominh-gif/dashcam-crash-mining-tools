"""Turn dedupe_pairs.json into actions: which new-pool videos may NOT be trained on, which eval candidates must be dropped.
Roles: manifest train/val/test (vn-web ids from vn-finetune/manifest.jsonl), holdout (holdout-crash/drives + phone files),
test_reserved (crash-new reserve=TEST), eval_normals (build_normals.TEST / val sets), train_eligible crash-new, kids_ped.
A pair counts when hits >= MIN_HITS (default 15 matched keyframe hashes, after flat/logo filter)."""
import os
import json, collections, sys
from pathlib import Path
T7 = Path(os.environ.get("CRASHMINE_ROOT", "data")); MIN_HITS = 15
sys.path.insert(0, str(Path(__file__).parent)); import build_normals as BN
man = collections.defaultdict(set)
for l in open(T7 / "vn-finetune/manifest.jsonl"):
    r = json.loads(l); man[r["source_video"]].add(r["split"])
seg = [json.loads(l) for l in open(T7 / "aplusvn2/label/segments.jsonl")]
grp = {("vn-crash-new" if s["source"] == "vn-crash-new" else "vn-kids-ped") + "__" + s["video"]: s["group"] for s in seg}
def role(n):
    s, v = n.split("__", 1)
    if s == "vn-web": return "manifest_" + ("+".join(sorted(man[v])) if v in man else "unused")
    if s.startswith("holdout"): return "holdout"
    if s == "vn-new": return "eval_" + ("test" if v in BN.TEST else "val")
    return grp.get(n, s)
P = [p for p in json.load(open(T7 / "aplusvn2/dedupe_pairs.json")) if p["hits"] >= MIN_HITS]
M = collections.Counter(); ex_train = collections.defaultdict(set); ex_eval = collections.defaultdict(set)
for p in P:
    ra, rb = role(p["a"]), role(p["b"]); M[(ra, rb)] += 1
    a, b = p["a"], p["b"]
    protected = lambda r: r.startswith("eval_") or r in ("holdout", "manifest_val", "manifest_test", "test_reserved")
    if ra in ("train_eligible", "kids_ped") and protected(rb): ex_train[a].add(b)       # new training video overlaps a locked set
    if ra == "test_reserved" and rb in ("train_eligible", "kids_ped", "manifest_train"): ex_train[b].add(a)
    if ra.startswith("eval_") and (rb.startswith("manifest_") or rb in ("train_eligible", "kids_ped", "test_reserved")): ex_eval[a].add(b)
out = dict(min_hits=MIN_HITS, pair_roles={f"{a} -> {b}": n for (a, b), n in sorted(M.items())},
           exclude_from_training={k: sorted(v) for k, v in ex_train.items()}, eval_normals_with_overlap={k: sorted(v) for k, v in ex_eval.items()})
json.dump(out, open(T7 / "aplusvn2/dedupe_actions.json", "w"), indent=1)
print(json.dumps(out["pair_roles"], indent=0)); print("exclude_from_training", len(ex_train), "eval_normals_with_overlap", len(ex_eval))
for k, v in ex_eval.items(): print("EVAL", k, v)
