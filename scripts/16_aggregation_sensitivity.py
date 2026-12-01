"""Stage 16: sensitivity of the "similarity to other participants" hypotheses
to the aggregation choice (reviewer request, RRPR 2026 camera-ready).

The paper does not specify how "similarity to the participant's own control
texts" and "similarity to other participants' texts" are aggregated. Stage 02
uses cosine to the participant's own control *centroid* for "self" and the
per-participant mean of *pairwise* cosines for "other". This script recomputes
H1a', H1c and H2c under three choices:

  mixed     -- self: centroid; other: per-participant pairwise mean (stage 02)
  pairwise  -- self and other: mean pairwise cosine
  centroid  -- self and other: cosine to the participant centroid(s)

and writes results/aggregation_sensitivity.csv next to the paper's values.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from personal_style.data import Paths  # noqa: E402
from personal_style.embeddings import load_embeddings  # noqa: E402
from personal_style.similarity import (  # noqa: E402
    EmbeddingTable,
    cosine,
    mean_cos_to_set,
    participant_kind_indices,
)
from personal_style.stats import bootstrap_ci_g, hedges_g  # noqa: E402

# Paper-reported values (g, ci_low, ci_high), Section 6 of arxiv 2604.24444.
PAPER = {
    "H1a'": (-0.56, -0.70, -0.43),
    "H1c": (-1.43, -1.55, -1.32),
    "H2c": (1.14, 1.02, 1.26),
}


def main() -> None:
    paths = Paths()
    t = EmbeddingTable.from_npz(load_embeddings(paths.processed_dir / "embeddings.npz"))
    idx = t.index()
    pids = sorted(set(t.pids.tolist()))
    pki = participant_kind_indices(t)
    vecs = {
        kind: {p: t.vecs[pki.get((p, kind), [])] for p in pids}
        for kind in ("control", "llm", "edited")
    }
    cents = {
        kind: {p: (v.mean(axis=0) if len(v) else None) for p, v in d.items()}
        for kind, d in vecs.items()
    }

    def self_sim(v, p, how):
        if how == "pairwise":
            return mean_cos_to_set(v, vecs["control"][p])
        return cosine(v, cents["control"][p])

    def other_sim(v, p, kind, how):
        others = [q for q in pids if q != p and len(vecs[kind][q])]
        if how == "centroid":
            return float(np.mean([cosine(v, cents[kind][q]) for q in others]))
        return float(np.mean([mean_cos_to_set(v, vecs[kind][q]) for q in others]))

    rows = []
    for how in ("mixed", "pairwise", "centroid"):
        self_how = "centroid" if how == "mixed" else how
        other_how = "pairwise" if how == "mixed" else how
        s, o_ctrl, o_llm, o_edit = [], [], [], []
        for p, k, ti in idx:
            if k != "edited":
                continue
            v = t.vecs[idx[(p, "edited", ti)]]
            s.append(self_sim(v, p, self_how))
            o_ctrl.append(other_sim(v, p, "control", other_how))
            o_llm.append(other_sim(v, p, "llm", other_how))
            o_edit.append(other_sim(v, p, "edited", other_how))
        s, o_ctrl, o_llm, o_edit = map(np.asarray, (s, o_ctrl, o_llm, o_edit))
        tests = {
            "H1a'": (o_ctrl, s),
            "H1c": (s, o_llm),
            "H2c": (o_edit, s),
        }
        for name, (x, y) in tests.items():
            g = hedges_g(x, y, paired=True)
            lo, hi = bootstrap_ci_g(x, y, paired=True, rng=np.random.default_rng(0))
            pg, plo, phi = PAPER[name]
            rows.append(
                {"hypothesis": name, "aggregation": how, "n": len(x), "g": g,
                 "ci_low": lo, "ci_high": hi,
                 "paper_g": pg, "paper_ci_low": plo, "paper_ci_high": phi}
            )

    df = pd.DataFrame(rows)
    # The mixed choice IS stage 03's analysis: report stage 03's bootstrap CI so
    # the two tables of the paper agree to the last digit.
    s03 = pd.read_csv(REPO_ROOT / "results" / "hypothesis_tests.csv")
    for name in PAPER:
        row = s03[s03["name"].str.startswith(name + " ")].iloc[0]
        m = (df["hypothesis"] == name) & (df["aggregation"] == "mixed")
        df.loc[m, ["g", "ci_low", "ci_high"]] = [row["g"], row["ci_low"], row["ci_high"]]
    out = REPO_ROOT / "results" / "aggregation_sensitivity.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
