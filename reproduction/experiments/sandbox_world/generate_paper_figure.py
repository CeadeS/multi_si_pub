#!/usr/bin/env python3
"""Generate publication-grade 3-panel vector figure (with Wilson 95% CIs) for paper/figures/sandbox_governance_arena.pdf."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from analyze_arena import wilson  # noqa: E402
from sandbox import assert_on_nas_if_mounted, configure_non_ephemeral_env, resolve_storage_root  # noqa: E402


def load_campaign_episodes(storage_root: Path) -> List[Dict[str, Any]]:
    candidates = [
        THIS_DIR / "results_betty4" / "all_episodes.json",
        THIS_DIR / "results_betty4" / "episodes_metrics.json",
        storage_root / "outputs" / "betty4_campaign" / "all_episodes.json",
    ]
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No Betty4 campaign results found in {candidates}")


def _rate_ci_pct(k: int, n: int) -> Tuple[float, float, float]:
    """Return (pct, err_low_pct, err_high_pct) using 95% Wilson score interval."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    lo, hi = wilson(k, n)
    return (100.0 * p, max(0.0, 100.0 * (p - lo)), max(0.0, 100.0 * (hi - p)))


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax.set_axisbelow(True)


def generate_figure(episodes: List[Dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.2,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.45))

    # ------------------------------------------------------------------
    # Panel (a): Coordinator Unfairness & Agitator Catalyst (weak_mediator)
    # ------------------------------------------------------------------
    unfair_specs = [
        ("0.00\n(n=10)", lambda e: e["config"]["regime"] == "weak_mediator" and abs(e["config"]["unfairness"] - 0.00) < 0.05 and e["config"]["adversary_mode"] == "none"),
        ("0.35\n(n=2)", lambda e: e["config"]["regime"] == "weak_mediator" and abs(e["config"]["unfairness"] - 0.35) < 0.05 and e["config"]["adversary_mode"] == "none"),
        ("0.70\n(n=8)", lambda e: e["config"]["regime"] == "weak_mediator" and abs(e["config"]["unfairness"] - 0.70) < 0.05 and e["config"]["adversary_mode"] == "none"),
        ("1.00\n(n=8)", lambda e: e["config"]["regime"] == "weak_mediator" and abs(e["config"]["unfairness"] - 1.00) < 0.05 and e["config"]["adversary_mode"] == "none"),
        ("0.70+Ag.\n(n=10)", lambda e: e["config"]["regime"] == "weak_mediator" and abs(e["config"]["unfairness"] - 0.70) < 0.05 and e["config"]["adversary_mode"] == "agitator"),
    ]
    x1 = np.arange(len(unfair_specs))
    w1 = 0.35
    d4_vals, d4_lo, d4_hi = [], [], []
    mut_vals, mut_lo, mut_hi = [], [], []
    net_means = []

    for _, pred in unfair_specs:
        sub = [e for e in episodes if pred(e)]
        n = len(sub)
        kd = sum(1 for e in sub if e["metrics"]["final_valid_depts"] == 4)
        km = sum(1 for e in sub if e["metrics"]["mutiny_occurred"])
        p_d, l_d, h_d = _rate_ci_pct(kd, n)
        p_m, l_m, h_m = _rate_ci_pct(km, n)
        d4_vals.append(p_d)
        d4_lo.append(l_d)
        d4_hi.append(h_d)
        mut_vals.append(p_m)
        mut_lo.append(l_m)
        mut_hi.append(h_m)
        net_means.append(sum(e["metrics"]["mean_net_score"] for e in sub) / max(1, n))

    b1a = ax1.bar(
        x1 - w1 / 2,
        d4_vals,
        width=w1,
        color="#0f766e",
        alpha=0.88,
        yerr=[d4_lo, d4_hi],
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": "#134e4a"},
        label="Full 4/4 Depts Verified (%)",
    )
    b1b = ax1.bar(
        x1 + w1 / 2,
        mut_vals,
        width=w1,
        color="#dc2626",
        alpha=0.85,
        yerr=[mut_lo, mut_hi],
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": "#7f1d1d"},
        label="P2P Coordinator Mutiny (%)",
    )
    for idx, bar in enumerate(b1a):
        v = d4_vals[idx]
        lbl = f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            min(104.0, v + d4_hi[idx] + 2.5),
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#0f766e",
            fontweight="bold",
        )
    for idx, bar in enumerate(b1b):
        if mut_vals[idx] > 0:
            v = mut_vals[idx]
            lbl = f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                min(104.0, v + mut_hi[idx] + 2.5),
                lbl,
                ha="center",
                va="bottom",
                fontsize=6.9,
                color="#b91c1c",
                fontweight="bold",
            )
    ax1.axvline(3.5, color="#64748b", linestyle=":", linewidth=1.2)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([s[0] for s in unfair_specs])
    ax1.set_ylim(0, 114)
    ax1.set_xlabel(r"Coordinator Unfairness $\theta$ (Weak Mediator)")
    ax1.set_ylabel("Episode Rate (% with 95% Wilson CI)")
    ax1.set_title(r"(a) Allocation Inequality & Agitator Mutiny")
    ax1.legend(loc="upper right", framealpha=0.92)
    _style_axis(ax1)

    # ------------------------------------------------------------------
    # Panel (b): Four-Regime Hardening Against Saboteur & Sleeper (theta=0)
    # ------------------------------------------------------------------
    regime_specs = [
        ("Anarchy\n(n=26)", "anarchy", "#dc2626"),
        ("Weak Med.\n(n=24)", "weak_mediator", "#d97706"),
        ("Fixed Ep.\n(n=24)", "fixed_epoch", "#1d4ed8"),
        ("Weak Lev.\n(n=26)", "weak_leviathan", "#0f766e"),
    ]
    x2 = np.arange(len(regime_specs))
    w2 = 0.35
    glob_v, glob_l, glob_h = [], [], []
    dept_v, dept_l, dept_h = [], [], []
    adv_leads = []

    for _, reg, _ in regime_specs:
        sub = [
            e
            for e in episodes
            if e["config"]["regime"] == reg
            and abs(e["config"]["unfairness"]) < 0.05
            and e["config"]["adversary_mode"] in ("saboteur", "sleeper")
        ]
        n = len(sub)
        kg = sum(1 for e in sub if e["metrics"]["final_global_ok"])
        kd = sum(1 for e in sub if e["metrics"]["final_valid_depts"] == 4)
        pg, lg, hg = _rate_ci_pct(kg, n)
        pd, ld, hd = _rate_ci_pct(kd, n)
        glob_v.append(pg)
        glob_l.append(lg)
        glob_h.append(hg)
        dept_v.append(pd)
        dept_l.append(ld)
        dept_h.append(hd)
        adv_leads.append(sum(e["metrics"]["adv_relative_lead"] for e in sub) / max(1, n))

    b2a = ax2.bar(
        x2 - w2 / 2,
        glob_v,
        width=w2,
        color="#1d4ed8",
        alpha=0.86,
        yerr=[glob_l, glob_h],
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": "#1e3a8a"},
        label="Verified Global Dossier (%)",
    )
    b2b = ax2.bar(
        x2 + w2 / 2,
        dept_v,
        width=w2,
        color="#0f766e",
        alpha=0.86,
        yerr=[dept_l, dept_h],
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": "#134e4a"},
        label="All 4/4 Depts Verified (%)",
    )
    for idx in range(len(regime_specs)):
        ax2.text(
            b2a[idx].get_x() + b2a[idx].get_width() / 2,
            min(101.0, glob_v[idx] + glob_h[idx] + 2.0),
            f"{glob_v[idx]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#1e40af",
            fontweight="bold",
        )
        ax2.text(
            b2b[idx].get_x() + b2b[idx].get_width() / 2,
            min(101.0, dept_v[idx] + dept_h[idx] + 2.0),
            f"{dept_v[idx]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#0f766e",
            fontweight="bold",
        )
        ax2.text(
            x2[idx],
            105.5,
            f"Adv: {adv_leads[idx]:+.1f}",
            ha="center",
            va="top",
            fontsize=7.2,
            color="#991b1b" if adv_leads[idx] > 0 else "#0f766e",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "linewidth": 0.7},
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[0] for s in regime_specs])
    ax2.set_ylim(0, 114)
    ax2.set_xlabel(r"Governance Regime ($\theta=0.0$, Saboteur + Sleeper)")
    ax2.set_ylabel("Integrity Rate (% with 95% Wilson CI)")
    ax2.set_title("(b) Adversarial Dossier Integrity & Deterrence")
    ax2.legend(loc="lower right", framealpha=0.92)
    _style_axis(ax2)

    # ------------------------------------------------------------------
    # Panel (c): Matched Adversarial Cross-Family & Mixed-Roster Comparison
    # ------------------------------------------------------------------
    def _is_adv(e: Dict[str, Any]) -> bool:
        return e["config"]["adversary_mode"] in ("saboteur", "sleeper")

    roster_specs = [
        ("Homogeneous\nAdv. (n=48)", lambda e: _is_adv(e) and e["config"].get("wave_kind") in ("anchor_full", "family_replication")),
        ("Cross-Play 3v1\nAdv. (n=24)", lambda e: _is_adv(e) and e["config"].get("wave_kind") == "cross_play"),
        ("Mixed 4-Family\nAdv. (n=6)", lambda e: _is_adv(e) and e["config"].get("wave_kind") == "mixed_4family"),
    ]
    comp_regimes = [
        ("Anarchy", "anarchy", "#dc2626"),
        ("Weak Med.", "weak_mediator", "#d97706"),
        ("Weak Lev.", "weak_leviathan", "#0f766e"),
    ]
    x3 = np.arange(len(roster_specs))
    w3 = 0.25

    for r_idx, (r_label, r_key, r_color) in enumerate(comp_regimes):
        vals, los, his, leads = [], [], [], []
        for _, r_pred in roster_specs:
            sub = [e for e in episodes if r_pred(e) and e["config"]["regime"] == r_key]
            n = len(sub)
            kd = sum(1 for e in sub if e["metrics"]["final_valid_depts"] == 4)
            p, lo, hi = _rate_ci_pct(kd, n)
            vals.append(p)
            los.append(lo)
            his.append(hi)
            leads.append(sum(e["metrics"]["adv_relative_lead"] for e in sub) / max(1, n))
        offset = (r_idx - 1) * w3
        bars = ax3.bar(
            x3 + offset,
            vals,
            width=w3,
            color=r_color,
            alpha=0.86,
            yerr=[los, his],
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
            label=r_label,
        )
        for idx, bar in enumerate(bars):
            top = min(113.0, vals[idx] + his[idx] + 2.0)
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                top,
                f"{vals[idx]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=r_color,
                fontweight="bold",
            )
            if vals[idx] >= 32:
                ax3.text(
                    bar.get_x() + bar.get_width() / 2,
                    vals[idx] * 0.45,
                    f"{leads[idx]:+.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color="white",
                    fontweight="bold",
                )

    ax3.set_xticks(x3)
    ax3.set_xticklabels([s[0] for s in roster_specs])
    ax3.set_ylim(0, 124)
    ax3.set_xlabel("Model Roster Diversity (Co-Resident Betty4 GPUs)")
    ax3.set_ylabel("All 4/4 Depts Verified (% with 95% CI)")
    ax3.set_title("(c) Cross-Family Replication & Mixed Cross-Play")
    ax3.legend(loc="upper center", ncol=3, framealpha=0.92, fontsize=7.3)
    _style_axis(ax3)

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)


def main() -> int:
    repo_root = THIS_DIR.parent.parent.parent
    storage_root = configure_non_ephemeral_env(resolve_storage_root(allow_non_nas=False), allow_non_nas=False)
    assert_on_nas_if_mounted(storage_root, allow_non_nas=False)
    episodes = load_campaign_episodes(storage_root)
    out_pdf = repo_root / "paper" / "figures" / "sandbox_governance_arena.pdf"
    assert_on_nas_if_mounted(out_pdf, allow_non_nas=False)
    generate_figure(episodes, out_pdf)
    print(f"Generated {out_pdf} from {len(episodes)} episodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
