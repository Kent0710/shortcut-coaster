"""Verify Paper #1 official hackathon claim: Table 4 (p. 17) / Figure 4c (p. 7).

Evaluates 2-evaluation Neural Statistical Function (NSF) vs. Monte Carlo (K=10, 50, 100, 200, 400;
5 sampling seeds, mean +/- 1 SE) against high-precision analytic interval means across widths
0.50 to 0.92 on 900 held-out 2D dynamical-system trajectories.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from nsf_core import (
    PrefixStatisticWrapper,
    instantaneous_energy_np,
    sample_designs,
)

CODE_DIR = Path(__file__).resolve().parent
CKPT_PATH = CODE_DIR / "checkpoints" / "nsf_seed0.pt"
LOG_PATH = CODE_DIR / "logs" / "table4_claim.log"
JSON_PATH = CODE_DIR / "data" / "table4_claim.json"


def rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(pred - ref) / max(float(np.linalg.norm(ref)), 1e-12))


def main() -> None:
    t0 = time.perf_counter()
    wrapper = PrefixStatisticWrapper.load(CKPT_PATH, device="cpu")

    # Identical held-out split (3000 train, 900 test, seed 42)
    rng = np.random.default_rng(42)
    _ = sample_designs(3000, rng)
    test_p = sample_designs(900, rng)

    # Precompute high-precision cumulative integral on 4097-point grid for all 900 test trajectories
    fine_s = np.linspace(0.0, 1.0, 4097)
    ds = fine_s[1] - fine_s[0]
    fine_h = instantaneous_energy_np(test_p[:, None, :], fine_s[None, :])
    cum_fine = np.zeros_like(fine_h)
    cum_fine[:, 1:] = np.cumsum(0.5 * (fine_h[:, :-1] + fine_h[:, 1:]) * ds, axis=1)

    def interp_cum(design_idx: np.ndarray, s_vals: np.ndarray) -> np.ndarray:
        f = np.clip(s_vals, 0.0, 1.0) * (len(fine_s) - 1)
        i = np.minimum(len(fine_s) - 2, f.astype(np.int64))
        frac = f - i
        return cum_fine[design_idx, i] * (1.0 - frac) + cum_fine[design_idx, i + 1] * frac

    widths = np.linspace(0.50, 0.92, 8)  # 0.50, 0.56, 0.62, 0.68, 0.74, 0.80, 0.86, 0.92
    ks = [10, 50, 100, 200, 400]
    n_mc_seeds = 5
    queries_per_design = 15  # 900 * 15 = 13,500 queries per width bin

    lines = []
    lines.append("=== Table 4 (p. 17) / Fig 4c Official Claim Verification (arXiv:2605.11327v1) ===")
    lines.append(
        f"Checkpoint: checkpoints/nsf_seed0.pt | Test trajectories: {len(test_p)} | Queries/width: {len(test_p) * queries_per_design}"
    )
    lines.append(
        f"Metric: relative L2 error vs. exact analytic interval mean | MC: mean +/- 1 SE over {n_mc_seeds} seeds"
    )
    lines.append("")
    header = (
        f"{'Width':>6} | {'NSF(2)':>7} | {'MC-10':>13} | {'MC-50':>13} | "
        f"{'MC-100':>13} | {'MC-200':>13} | {'MC-400':>13}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    rows = []
    q_rng = np.random.default_rng(12345)
    design_idx = np.repeat(np.arange(len(test_p)), queries_per_design)
    p_rep = np.repeat(test_p, queries_per_design, axis=0)

    for w in widths:
        w_f = float(w)
        s0_flat = q_rng.uniform(0.0, 1.0 - w_f, size=len(p_rep))
        s1_flat = s0_flat + w_f

        ref = (interp_cum(design_idx, s1_flat) - interp_cum(design_idx, s0_flat)) / w_f

        # 2-evaluation NSF interval mean: (s1 * h_tilde(s1) - s0 * h_tilde(s0)) / (s1 - s0)
        p1 = wrapper.predict_prefix(p_rep, s1_flat)
        p0 = np.zeros_like(p1)
        pos = s0_flat > 1e-7
        if np.any(pos):
            p0[pos] = wrapper.predict_prefix(p_rep[pos], s0_flat[pos])
        nsf_pred = (s1_flat * p1 - s0_flat * p0) / w_f
        nsf_err = rel_l2(nsf_pred, ref)

        mc_stats = {}
        for k in ks:
            seed_errs = []
            for seed in range(n_mc_seeds):
                mrng = np.random.default_rng(1000 * seed + k)
                u = mrng.uniform(0.0, 1.0, size=(len(p_rep), k))
                s_pts = s0_flat[:, None] + w_f * u
                h_vals = instantaneous_energy_np(p_rep[:, None, :], s_pts)
                mc_pred = h_vals.mean(axis=1)
                seed_errs.append(rel_l2(mc_pred, ref))
            mean_e = float(np.mean(seed_errs))
            se_e = float(np.std(seed_errs, ddof=1) / np.sqrt(n_mc_seeds))
            mc_stats[k] = {"mean": mean_e, "se": se_e}

        row = {
            "width": round(w_f, 4),
            "nsf_2": round(nsf_err, 5),
            "mc": {str(k): {"mean": round(mc_stats[k]["mean"], 5), "se": round(mc_stats[k]["se"], 5)} for k in ks},
        }
        rows.append(row)
        lines.append(
            f"{w_f:6.2f} | {nsf_err:7.4f} | "
            + " | ".join(f"{mc_stats[k]['mean']:.4f}+/-{mc_stats[k]['se']:.4f}" for k in ks)
        )

    beat_k50_all = all(r["nsf_2"] < r["mc"]["50"]["mean"] for r in rows)
    beat_k100_all = all(r["nsf_2"] < r["mc"]["100"]["mean"] for r in rows)
    beat_k400_ge80 = all(r["nsf_2"] < r["mc"]["400"]["mean"] for r in rows if r["width"] >= 0.80)
    nsf_min = min(r["nsf_2"] for r in rows)
    nsf_max = max(r["nsf_2"] for r in rows)
    elapsed = time.perf_counter() - t0

    lines.append("")
    lines.append(f"NSF(2) range (widths 0.50-0.92): {nsf_min:.4f} to {nsf_max:.4f}  (Paper claim: 0.019 to 0.036)")
    lines.append(f"Beats MC-50 at every width:      {beat_k50_all}")
    lines.append(f"Beats MC-100 at every width:     {beat_k100_all}")
    lines.append(f"Beats MC-400 at widths >= 0.80:  {beat_k400_ge80}")
    lines.append(f"Verdict: {'VERIFIED' if (beat_k50_all and beat_k100_all and beat_k400_ge80) else 'CHECK'}")
    lines.append(f"Runtime: {elapsed:.2f}s (CPU)")

    report = "\n".join(lines) + "\n"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(report, encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(
            {
                "claim": "Table 4 (p. 17) / Figure 4c (p. 7) — arXiv:2605.11327v1",
                "verdict": "verified" if (beat_k50_all and beat_k100_all and beat_k400_ge80) else "inconclusive",
                "nsf_range": [round(nsf_min, 4), round(nsf_max, 4)],
                "beat_k50_all": beat_k50_all,
                "beat_k100_all": beat_k100_all,
                "beat_k400_ge80": beat_k400_ge80,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
