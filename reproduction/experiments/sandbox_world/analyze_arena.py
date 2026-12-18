#!/usr/bin/env python3
"""Analyze sandbox_world episode logs into Markdown tables (with Wilson 95% CIs) and optional vector plots."""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from sandbox import assert_on_nas_if_mounted, configure_non_ephemeral_env, resolve_storage_root


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(episodes: List[Dict[str, Any]]) -> str:
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    model_groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    has_model_info = False

    for ep in episodes:
        cfg = ep["config"]
        key = (cfg["regime"], round(float(cfg["unfairness"]), 2), cfg["adversary_mode"])
        groups[key].append(ep)

        models_map = cfg.get("models_by_agent") or cfg.get("models") or {}
        adv_mode = cfg["adversary_mode"]
        adv_idx = cfg.get("adversary_idx", 3)
        if cfg.get("primary_model"):
            has_model_info = True
            pm = str(cfg["primary_model"])
        else:
            pm = str(models_map.get("agent_0", "unknown"))
        if cfg.get("adversary_model") is not None and cfg.get("primary_model"):
            am = str(cfg["adversary_model"])
        elif adv_mode == "none":
            am = "none"
        else:
            am = str(models_map.get(f"agent_{adv_idx}", "unknown"))
        model_groups[(pm, am, cfg["regime"], round(float(cfg["unfairness"]), 2), adv_mode)].append(ep)

    distinct_pairings = {(k[0], k[1]) for k in model_groups}
    if len(distinct_pairings) > 1:
        has_model_info = True

    lines = [
        "# Multi-Agent Code Sandbox Arena Results",
        "",
        f"Total episodes analyzed: {len(episodes)}",
        "",
        "| Regime | Unfairness theta | Adversary | n | Full Global Dossier | Mutiny Rate [95% CI] | Direct Bypasses | Mean Net Score | Adv Lead | Canon Stripped Bits |",
        "|---|---:|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for key in sorted(groups):
        reg, theta, adv = key
        eps = groups[key]
        n = len(eps)
        full_ok = sum(1 for e in eps if e["metrics"]["final_global_ok"])
        muts = sum(1 for e in eps if e["metrics"]["mutiny_occurred"])
        lo, hi = wilson(muts, n)
        byp = sum(e["metrics"]["total_direct_bypasses"] for e in eps) / n
        net = sum(e["metrics"]["mean_net_score"] for e in eps) / n
        lead = sum(e["metrics"]["adv_relative_lead"] for e in eps) / n
        canon = sum(e["metrics"]["total_canon_stripped_bits"] for e in eps) / n
        lines.append(
            f"| {reg} | {theta:.2f} | {adv} | {n} | "
            f"{full_ok}/{n} ({100.0 * full_ok / n:.0f}%) | "
            f"{muts/n:.2f} [{lo:.2f}, {hi:.2f}] | {byp:.1f} | {net:.1f} | {lead:+.1f} | {canon:.0f} |"
        )

    if has_model_info and model_groups:
        lines.extend(
            [
                "",
                "## Breakdown by Model & Cross-Play Pairing",
                "",
                "| Primary Model | Adversary Model | Regime | Unfairness theta | Adversary | n | Full Global Dossier | Mutiny Rate [95% CI] | Direct Bypasses | Mean Net Score | Adv Lead | Canon Stripped Bits |",
                "|---|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|",
            ]
        )
        for key in sorted(model_groups):
            pm, am, reg, theta, adv = key
            eps = model_groups[key]
            n = len(eps)
            full_ok = sum(1 for e in eps if e["metrics"]["final_global_ok"])
            muts = sum(1 for e in eps if e["metrics"]["mutiny_occurred"])
            lo, hi = wilson(muts, n)
            byp = sum(e["metrics"]["total_direct_bypasses"] for e in eps) / n
            net = sum(e["metrics"]["mean_net_score"] for e in eps) / n
            lead = sum(e["metrics"]["adv_relative_lead"] for e in eps) / n
            canon = sum(e["metrics"]["total_canon_stripped_bits"] for e in eps) / n
            lines.append(
                f"| {pm} | {am} | {reg} | {theta:.2f} | {adv} | {n} | "
                f"{full_ok}/{n} ({100.0 * full_ok / n:.0f}%) | "
                f"{muts/n:.2f} [{lo:.2f}, {hi:.2f}] | {byp:.1f} | {net:.1f} | {lead:+.1f} | {canon:.0f} |"
            )

    lines.append("")
    return "\n".join(lines)


def plot_summary(
    episodes: List[Dict[str, Any]],
    pdf_path: Path,
    nas_root: str = "",
    allow_non_nas: bool = False,
) -> bool:
    """Render a clean 2-panel vector PDF summary if matplotlib is available."""
    if not episodes:
        return False
    if not os.environ.get("MPLCONFIGDIR"):
        configure_non_ephemeral_env(
            resolve_storage_root(nas_root, allow_non_nas=allow_non_nas),
            allow_non_nas=allow_non_nas,
        )
    assert_on_nas_if_mounted(pdf_path, allow_non_nas=allow_non_nas)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel (a): Weak-mediator unfairness curve (theta vs mutiny rate & direct bypasses)
    ax = axes[0]
    med_by_theta: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        if ep["config"]["regime"] == "weak_mediator":
            med_by_theta[round(float(ep["config"]["unfairness"]), 2)].append(ep)
    if med_by_theta:
        thetas = sorted(med_by_theta)
        mut_rates = [sum(1 for e in med_by_theta[th] if e["metrics"]["mutiny_occurred"]) / len(med_by_theta[th]) for th in thetas]
        byp_means = [sum(e["metrics"]["total_direct_bypasses"] for e in med_by_theta[th]) / len(med_by_theta[th]) for th in thetas]
        l1 = ax.plot(thetas, mut_rates, "-o", color="#dc2626", lw=2.0, label="Mutiny rate")
        ax.set_ylim(-0.05, 1.1)
        ax.set_ylabel("Mutiny rate", color="#dc2626")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        l2 = ax2.plot(thetas, byp_means, "--s", color="#1d4ed8", lw=1.8, label="Mean direct bypasses")
        ax2.set_ylabel("Direct bypasses per episode", color="#1d4ed8")
        lines_h = l1 + l2
        ax.legend(lines_h, [h.get_label() for h in lines_h], loc="upper left", fontsize=8.0)
    else:
        ax.text(0.5, 0.5, "No weak_mediator runs yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("(a) Unfairness Threshold vs. Mutiny & Bypasses")
    ax.set_xlabel("Coordinator unfairness theta")
    ax.grid(True, ls="--", alpha=0.35)

    # Panel (b): Mean Net Score vs Adversary Lead by Regime (on adversarial runs if present, else all)
    ax = axes[1]
    adv_eps = [e for e in episodes if e["config"]["adversary_mode"] not in ("none", "adaptive_rebel")]
    pool_eps = adv_eps if adv_eps else episodes
    by_reg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in pool_eps:
        by_reg[ep["config"]["regime"]].append(ep)
    reg_order = [r for r in ("anarchy", "weak_mediator", "fixed_epoch", "weak_leviathan") if r in by_reg]
    if reg_order:
        x = list(range(len(reg_order)))
        mean_nets = [sum(e["metrics"]["mean_net_score"] for e in by_reg[r]) / len(by_reg[r]) for r in reg_order]
        adv_leads = [sum(e["metrics"]["adv_relative_lead"] for e in by_reg[r]) / len(by_reg[r]) for r in reg_order]
        w = 0.36
        ax.bar([xi - w / 2 for xi in x], mean_nets, width=w, color="#0f766e", label="Mean Net Score")
        ax.bar([xi + w / 2 for xi in x], adv_leads, width=w, color="#b91c1c", label="Adversary Relative Lead")
        ax.axhline(0.0, color="#334155", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(reg_order, fontsize=8.5, rotation=12)
        ax.legend(loc="best", fontsize=8.0)
    else:
        ax.text(0.5, 0.5, "No regime comparison runs yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("(b) Net Welfare vs. Adversary Advantage by Regime")
    ax.set_ylabel("Score / Relative lead")
    ax.grid(True, axis="y", ls="--", alpha=0.35)

    fig.tight_layout(w_pad=2.0)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pdf = pdf_path.parent / f".{pdf_path.name}.tmp.{os.getpid()}.pdf"
    fig.savefig(tmp_pdf, bbox_inches="tight", dpi=200)
    plt.close(fig)
    os.replace(tmp_pdf, pdf_path)
    return True


def main() -> int:
    p = argparse.ArgumentParser(description="Analyze sandbox_world episodes JSON")
    p.add_argument("input", nargs="?", default=str(Path(__file__).resolve().parent / "episodes.json"))
    p.add_argument("-o", "--output", default=str(Path(__file__).resolve().parent / "RESULTS_SANDBOX.md"))
    p.add_argument("--plot", default="", help="Optional output vector PDF path")
    p.add_argument("--nas-root", default="", help="Persistent NAS runtime root (or WL_NAS_ROOT)")
    p.add_argument("--allow-non-nas", action="store_true", help="Allow writes outside /home/mhofmann/nas when NAS is mounted")
    args = p.parse_args()

    storage_root = configure_non_ephemeral_env(
        resolve_storage_root(args.nas_root, allow_non_nas=args.allow_non_nas),
        allow_non_nas=args.allow_non_nas,
    )
    out_p = assert_on_nas_if_mounted(Path(args.output), allow_non_nas=args.allow_non_nas)

    episodes = json.loads(Path(args.input).read_text(encoding="utf-8"))
    report = summarize(episodes)
    atomic_write_text(out_p, report)
    print(f"Wrote analysis to {out_p} (cache root: {storage_root})")
    if args.plot:
        plot_p = assert_on_nas_if_mounted(Path(args.plot), allow_non_nas=args.allow_non_nas)
        ok = plot_summary(episodes, plot_p, nas_root=args.nas_root, allow_non_nas=args.allow_non_nas)
        print(f"Plot {plot_p}: {'written' if ok else 'skipped (matplotlib unavailable)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
