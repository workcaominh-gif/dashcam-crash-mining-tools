"""Cross-source near-duplicate video finder from the keyframe dHash index (phash_index.py).

A video pair is reported when >= MIN_HITS of A's keyframe hashes have a hash of B within HAM bits, after
dropping flat frames and hashes that occur in >= LOGO_VIDEOS videos (channel intros / logos / end cards).
Usage: python3 dedupe.py   -> $CRASHMINE_ROOT/aplusvn2/dedupe_pairs.json (+ prints a summary)
"""
import os
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

T7 = Path(os.environ.get("CRASHMINE_ROOT", "data")); HASH = T7 / "aplusvn2/hashes"
HAM, MIN_HITS, LOGO_VIDEOS, BUCKET_CAP = 5, 6, 4, 4000
POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def popcount(x):
    x = x.view(np.uint8).reshape(*x.shape, 8)
    return POP[x].sum(-1)


def main():
    names, hs, vid = [], [], []
    for k, f in enumerate(sorted(HASH.glob("*.npz"))):
        z = np.load(f); names.append(f.stem); hs.append(z["h"]); vid.append(np.full(len(z["h"]), k, np.int32))
    H = np.concatenate(hs); V = np.concatenate(vid); n = len(H)
    pc = popcount(H.copy()); keep = (pc >= 10) & (pc <= 54)  # flat frames carry no identity
    u, inv, _ = np.unique(H, return_inverse=True, return_counts=True)
    nv = np.zeros(len(u), np.int32)
    for k in range(len(names)):
        nv[np.unique(inv[V == k])] += 1
    keep &= nv[inv] < LOGO_VIDEOS
    idx = np.where(keep)[0]; H2 = H[idx]; V2 = V[idx]
    print(f"{len(names)} videos, {n} hashes, {len(idx)} kept after flat/logo filter", file=sys.stderr)
    hit = defaultdict(set)  # (a,b) -> set of a-hash ids
    for t in range(8):
        blk = ((H2 >> np.uint64(8 * t)) & np.uint64(255)).astype(np.int32)
        order = np.argsort(blk, kind="stable"); sb = blk[order]
        bounds = np.searchsorted(sb, np.arange(257))
        for b in range(256):
            ids = order[bounds[b]:bounds[b + 1]]
            if len(ids) < 2 or len(ids) > BUCKET_CAP: continue
            x = H2[ids]; d = popcount(x[:, None] ^ x[None, :]) <= HAM
            ii, jj = np.nonzero(d)
            m = V2[ids[ii]] != V2[ids[jj]]
            for i, j in zip(ids[ii[m]], ids[jj[m]]):
                hit[(int(V2[i]), int(V2[j]))].add(int(i))
    cnt = np.bincount(V2, minlength=len(names))
    pairs = [{"a": names[a], "b": names[b], "hits": len(s), "a_kept_hashes": int(cnt[a]), "frac_a": round(len(s) / max(cnt[a], 1), 3)}
             for (a, b), s in hit.items() if len(s) >= MIN_HITS]
    pairs.sort(key=lambda p: -p["hits"])
    json.dump(pairs, open(T7 / "aplusvn2/dedupe_pairs.json", "w"), indent=0)
    print(len(pairs), "directed pairs with >=", MIN_HITS, "hits")

if __name__ == "__main__": main()
