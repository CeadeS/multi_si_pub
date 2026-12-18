#!/usr/bin/env python3
"""Generate publication figures for the Springer governance manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repro.model import anchor_params, delta_crit, plausible_ranges, q_max_tolerable, ModelParams
from repro.plot_style import apply_style


def generate_phase_and_monitoring(out_path: Path) -> None:
    """Two-panel figure: (a) patience-free vs patience-required phase diagram,
    (b) critical discount factor delta*(q) vs detection-failure probability q.
    """
    apply_style()
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # ------------------------------------------------------------------
    # Panel (a): Phase Diagram in (beta_D, beta_alpha)
    # ------------------------------------------------------------------
    bD = np.linspace(0.0, 1.4, 400)
    beta_kappa_ex = 0.5

    # Patience-free regime: beta_alpha >= beta_D (clamped to y<=1.15)
    ax1.fill_between(
        bD,
        np.minimum(bD, 1.15),
        1.15,
        where=(bD <= 1.15),
        color="#bbf7d0",
        alpha=0.75,
        label=r"Coordination regime: $\beta_\alpha \geq \beta_D$ ($\delta^*(q)=0$)",
    )

    # Dilemma regime: beta_alpha < beta_D
    ax1.fill_between(
        bD,
        0.0,
        np.minimum(bD, 1.15),
        color="#fef3c7",
        alpha=0.80,
        label=r"Dilemma regime ($\delta \geq \delta^*(q)$)",
    )

    # Immediate-enforcement C1*(q) myopic boundaries for beta_kappa = 0.5
    c1_q0 = np.clip(bD - beta_kappa_ex, 0.0, 1.15)
    c1_q03 = np.clip(bD - 0.7 * beta_kappa_ex, 0.0, 1.15)

    ax1.fill_between(
        bD,
        c1_q0,
        np.minimum(bD, 1.15),
        color="#bfdbfe",
        alpha=0.45,
        label=r"Immediate sanction gain ($\beta_\kappa=0.5$)",
    )

    ax1.plot(bD, bD, color="#0f172a", linewidth=2.2, label=r"Phase boundary $\beta_\alpha = \beta_D$")
    ax1.plot(bD, c1_q0, color="#1d4ed8", linewidth=1.8, label=r"Immediate deterrence $\mathrm{C1}^*(q=0)$")
    ax1.plot(
        bD,
        c1_q03,
        color="#1d4ed8",
        linewidth=1.6,
        linestyle="--",
        label=r"Immediate deterrence $\mathrm{C1}^*(q=0.3)$",
    )
    ax1.axhline(1.0, color="#475569", linestyle=":", linewidth=1.4, label=r"Info. ceiling $\hat{\alpha}_{\mathrm{MI}} \leq 1$ ($\psi=\mathrm{id}$)")

    params = anchor_params()
    ax1.plot(
        params.beta_D,
        params.beta_alpha,
        marker="o",
        markersize=7.5,
        color="#0f172a",
        markerfacecolor="white",
        markeredgewidth=1.8,
        zorder=8,
    )
    ax1.annotate(
        rf"Anchor ({params.beta_D}, {params.beta_alpha})",
        xy=(params.beta_D, params.beta_alpha),
        xytext=(0.14, 0.57),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9),
        fontsize=8.0,
        color="#0f172a",
    )

    ax1.text(0.32, 0.88, "Coordination regime\n(robust to any $q<1$)", ha="center", va="center", fontsize=8.5, color="#14532d", fontweight="bold")
    ax1.text(1.16, 0.60, "Dilemma regime\n(needs $\\delta \\geq \\delta^*(q)$)", ha="center", va="center", fontsize=8.2, color="#78350f",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef3c7", edgecolor="none", alpha=0.75))

    ax1.set_xlim(0.0, 1.4)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_xlabel(r"Defection temptation $\beta_D$")
    ax1.set_ylabel(r"Coordination value $\beta_\alpha$")
    ax1.set_title("(a) Phase Structure and Immediate Deterrence")
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", framealpha=0.94, fontsize=7.0)

    # ------------------------------------------------------------------
    # Panel (b): delta*(q) vs q
    # ------------------------------------------------------------------
    g = 0.3
    delta_ref = 0.95
    q_grid = np.linspace(0.0, 0.5, 251)
    ratios = [1, 2, 5, 10]
    colors = ["#1d4ed8", "#15803d", "#d97706", "#7c3aed"]

    ax2.axvspan(0.0, 0.3, color="#fef3c7", alpha=0.35, label=r"Prior $q \in [0, 0.3]$")
    for ratio, color in zip(ratios, colors):
        keff = ratio * g
        # Construct matching parameters (beta_alpha = 0.3, beta_D = 0.6, beta_kappa = keff - 0.3)
        d_vals = np.array([g / (g + (1.0 - q) * keff) for q in q_grid])
        p_tmp = ModelParams(beta_kappa=max(0.0, keff - 0.3), beta_alpha=0.3, beta_D=0.3 + g, beta_Omega=0.1, beta_ell=0.3)
        qbar = 1.0 - (1.0 - delta_ref) * g / (delta_ref * keff)
        # Cross-check with model.q_max_tolerable
        qbar_model = q_max_tolerable(p_tmp, delta_ref)
        assert abs(qbar - qbar_model) < 1e-9
        ax2.plot(
            q_grid,
            d_vals,
            color=color,
            linewidth=2.0,
            label=rf"$\kappa_{{\mathrm{{eff}}}}/g={ratio}$ ($\bar{{q}}={qbar:.3f}$)",
        )

    ax2.axhline(delta_ref, color="#dc2626", linestyle=":", linewidth=1.6, label=rf"$\delta={delta_ref}$ bound")
    ax2.text(
        0.39,
        0.79,
        "Stable above curve\n($\\delta \\geq \\delta^*(q)$)",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )

    ax2.set_xlim(0.0, 0.5)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel(r"Detection-failure probability $q$")
    ax2.set_ylabel(r"Critical discount factor $\delta^*(q)$")
    ax2.set_title(r"(b) Required Patience vs. Monitoring Noise")
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.915),
        framealpha=0.95,
        fontsize=7.3,
        ncol=2,
        title=r"$\delta^*(q) = g/(g+(1-q)\kappa_{\mathrm{eff}}),\; g=0.3$ ($\bar{q}$ at $\delta=0.95$)",
        title_fontsize=7.7,
    )

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)


def generate_stability_and_sensitivity(
    results_path: Path, range_sens_path: Path, out_path: Path
) -> None:
    """Two-panel figure from canonical JSONs:
    (a) V_dynamic(N), V_C2*(N), and exact zero-baseline N-independent line,
    (b) Global sensitivity ranking (Sobol total-order ST and Range Sensitivity S).
    """
    apply_style()
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
    })

    results = json.loads(results_path.read_text(encoding="utf-8"))
    range_sens = json.loads(range_sens_path.read_text(encoding="utf-8"))

    uniform = results["runs"]["uniform"]
    by_n = uniform["volume_by_N"]
    v_c1_dyn_overall = uniform["metrics"]["volume"]["V_C1_dynamic"]
    sobol = uniform["sobol"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # ------------------------------------------------------------------
    # Panel (a): Group Size N vs Stability Volume
    # ------------------------------------------------------------------
    n_vals = sorted(int(k) for k in by_n.keys())
    v_dyn = [100.0 * by_n[str(n)]["V_dynamic"] for n in n_vals]
    v_c2 = [100.0 * by_n[str(n)]["V_C2"] for n in n_vals]

    ax1.plot(n_vals, v_dyn, marker="o", linewidth=2.2, markersize=6, color="#1d4ed8", label=r"Certified $V_{\mathrm{dynamic}}$ ($\mathrm{C1}^{**} \wedge \mathrm{C2}^*$)")
    ax1.plot(n_vals, v_c2, marker="s", linewidth=1.8, markersize=5, linestyle="--", color="#0f766e", label=r"Certified participation $V_{\mathrm{C2}^*}$")
    ax1.axhline(100.0 * v_c1_dyn_overall, color="#475569", linestyle="-.", linewidth=1.5, label=rf"Zero outside option $\Pr[\mathrm{{C1}}^{{**}}]$ ({100*v_c1_dyn_overall:.1f}%, $N$-indep.)")
    ax1.axhline(95.0, color="#dc2626", linestyle=":", linewidth=1.4, label="95% stability threshold")
    ax1.axvline(4, color="#f59e0b", linestyle="--", linewidth=1.3, alpha=0.8, label=r"$N=4$ ($>95\%$ threshold)")

    ax1.annotate(f"N=2: {v_dyn[0]:.1f}%", xy=(2, v_dyn[0]), xytext=(2.45, 84.5),
                 arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.9), fontsize=8.2, color="#1d4ed8")
    ax1.annotate(f"N=4: {v_dyn[2]:.1f}%", xy=(4, v_dyn[2]), xytext=(4.45, 92.2),
                 arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.9), fontsize=8.2, color="#1d4ed8")

    ax1.set_xticks(n_vals)
    ax1.set_xlim(1.7, 10.3)
    ax1.set_ylim(82.0, 101.2)
    ax1.set_xlabel("Coalition group size $N$")
    ax1.set_ylabel("Stability volume under uniform prior (%)")
    ax1.set_title("(a) Stability Volume Across Coalition Group Size")
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", framealpha=0.94, fontsize=7.2)

    # ------------------------------------------------------------------
    # Panel (b): Global Sensitivity Ranking (Sobol ST & Range Sensitivity S)
    # ------------------------------------------------------------------
    p_names = sobol["parameter_names"]
    out_idx = sobol["output_names"].index("s_dynamic")
    st_map = {p: float(sobol["S_total"][i][out_idx]) for i, p in enumerate(p_names)}
    s_map = {p: float(range_sens["parameters"][p]["S"]) for p in p_names}

    # Sort ascending so highest appears at top of horizontal bar chart
    ordered = sorted(p_names, key=lambda p: st_map[p])
    labels_tex = {
        "beta_Omega": r"Oversight value $\beta_\Omega$",
        "delta": r"Discount factor $\delta$",
        "beta_D": r"Temptation $\beta_D$",
        "beta_alpha": r"Coord. quality $\beta_\alpha$",
        "N": r"Group size $N$",
        "beta_ell": r"Removal gain $\beta_\ell$",
        "beta_kappa": r"Conflict cost $\beta_\kappa$",
        "q_detect": r"Detection failure $q$",
    }

    y = np.arange(len(ordered))
    h = 0.36
    st_vals = [st_map[p] for p in ordered]
    s_vals = [s_map[p] for p in ordered]

    bars1 = ax2.barh(y + h / 2, st_vals, height=h, color="#0f766e", alpha=0.88, label=r"Sobol total-order $S_T$ (margin)")
    bars2 = ax2.barh(y - h / 2, s_vals, height=h, color="#d97706", alpha=0.85, label=r"Range sensitivity $S$ (volume)")

    for bar, val in zip(bars1, st_vals):
        txt = f"{val:.3f}" if val < 0.01 else f"{val:.2f}"
        ax2.text(val + 0.012, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=7.5, color="#0f766e")
    for bar, val in zip(bars2, s_vals):
        txt = f"{val:.3f}" if val < 0.01 else f"{val:.2f}"
        ax2.text(val + 0.012, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=7.5, color="#b45309")

    ax2.set_yticks(y)
    ax2.set_yticklabels([labels_tex[p] for p in ordered], fontsize=8.5)
    ax2.set_xlim(0.0, 0.80)
    ax2.set_xlabel("Sensitivity index")
    ax2.set_title("(b) Global Sensitivity Ranking (Uniform Prior)")
    ax2.grid(True, alpha=0.25, axis="x", linestyle="--")
    ax2.legend(loc="lower right", framealpha=0.92, fontsize=7.6)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    fig_dir = repo_root / "paper" / "figures"
    doc_dir = repo_root / "reproduction" / "documentation" / "revision_experiments_jair"

    generate_phase_and_monitoring(fig_dir / "governance_phase_monitoring.pdf")
    generate_stability_and_sensitivity(
        doc_dir / "RESULTS.json",
        doc_dir / "RANGE_SENSITIVITY.json",
        fig_dir / "governance_stability_sensitivity.pdf",
    )
    print("Generated governance_phase_monitoring.pdf and governance_stability_sensitivity.pdf")


if __name__ == "__main__":
    main()
