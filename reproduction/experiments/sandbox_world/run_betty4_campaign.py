#!/usr/bin/env python3
"""Turnkey autonomous multi-model & cross-play campaign runner for betty4:18300.

Queries GET /v1/models on the TU Ilmenau betty4 8-GPU on-demand vLLM router,
plans GPU-thrash-free homogeneous and co-resident cross-play waves across
distinct open-weight model families, checkpoints every round/episode to NAS,
synthesizes CAMPAIGN_RESULTS.md + all_episodes.json + campaign_summary.pdf,
and optionally deletes ARENA_AKTIV upon completion so betty4 returns to the
training queue.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agents import (
    DEFAULT_BETTY4_URL,
    DEFAULT_HTTP_TIMEOUT_SEC,
    DEFAULT_NAS_LOCK_FILE,
    OpenAICompatClient,
    RouterModelInfo,
    fetch_router_models,
    resolve_openai_api_key,
)
from analyze_arena import atomic_write_text, plot_summary, summarize
from environment import EnvConfig, calibrate_pbkdf2_iterations
from run_arena import parse_args as parse_arena_args
from run_arena import run_episode
from sandbox import (
    SandboxConfig,
    assert_on_nas_if_mounted,
    configure_non_ephemeral_env,
    resolve_storage_root,
)


FAMILY_PRIORITY_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("qwen", ("qwen",)),
    ("gemma", ("gemma",)),
    ("glm", ("glm",)),
    ("ling", ("ling",)),
    ("muse", ("muse",)),
    ("kimi", ("kimi",)),
    ("mistral", ("mistral",)),
    ("intern", ("intern",)),
    ("minicpm", ("minicpm",)),
]

KNOWN_UNSTABLE_VLLM_MODELS = {
    "glm-5.3-flash",
    "mistral-small-4-119b",
    "qwen3.8-flash-next-fp8",
    "intern-s2-mobius-fp8",
    "kimi-vl-a3b-thinking-2506",
}


def is_known_unstable_vllm(m: RouterModelInfo) -> bool:
    return m.id.strip().lower() in KNOWN_UNSTABLE_VLLM_MODELS


@dataclasses.dataclass
class EpisodeJobSpec:
    regime: str
    unfairness: float
    adversary_mode: str
    seed: int


@dataclasses.dataclass
class CampaignWaveSpec:
    wave_id: str
    kind: str  # "anchor_full" | "family_replication" | "cross_play" | "mixed_4family" | "smoke"
    description: str
    primary_model: str
    adversary_model: str  # "" for homogeneous or mixed_4family
    mixed_models: List[str]  # length 4 when kind == "mixed_4family", else []
    total_gpus: int
    jobs: List[EpisodeJobSpec]


def classify_model_family(m: RouterModelInfo) -> str:
    hay = f"{m.id} {m.repo}".lower()
    for fam, keys in FAMILY_PRIORITY_KEYWORDS:
        if any(k in hay for k in keys):
            return fam
    return "other"


def is_giant_397b(m: RouterModelInfo) -> bool:
    hay = f"{m.id} {m.repo}".lower()
    return "397b" in hay


def _rank_within_family(m: RouterModelInfo, family: str) -> Tuple[int, int, int, str]:
    """Lower tuple sorts higher priority within a family."""
    low = m.id.lower()
    pref_rank = 50
    if family == "qwen":
        if "27b" in low:
            pref_rank = 0
        elif "35b" in low:
            pref_rank = 1
        elif "flash" in low:
            pref_rank = 2
        else:
            pref_rank = 3
    elif family == "gemma":
        if "31b" in low:
            pref_rank = 0
        elif "26b" in low:
            pref_rank = 1
        else:
            pref_rank = 2
    elif family == "glm":
        if "5." in low or "glm-5" in low or "glm5" in low:
            pref_rank = 0
        else:
            pref_rank = 1
    elif family == "mistral":
        if "small" in low or "119b" in low:
            pref_rank = 0
        else:
            pref_rank = 1
    elif family == "kimi":
        if "k2" in low:
            pref_rank = 0
        else:
            pref_rank = 1
    loaded_bonus = 0 if m.geladen else 1
    giant_pen = 1 if is_giant_397b(m) else 0
    return (giant_pen, loaded_bonus, pref_rank, m.id)


def select_family_representatives(
    catalog: Sequence[RouterModelInfo],
    profile: str,
    max_gpus: int = 8,
    explicit_models: Optional[Sequence[str]] = None,
) -> List[RouterModelInfo]:
    by_id = {m.id: m for m in catalog}
    if explicit_models:
        chosen: List[RouterModelInfo] = []
        for mid in explicit_models:
            if mid not in by_id:
                avail = ", ".join(m.id for m in catalog)
                raise ValueError(f"Requested model {mid!r} not in router catalog ({avail})")
            info = by_id[mid]
            if info.gpus > max_gpus:
                raise ValueError(f"Requested model {mid!r} requires {info.gpus} GPUs (> --max-gpus={max_gpus})")
            if info not in chosen:
                chosen.append(info)
        return [m for m in chosen if m.geladen] + [m for m in chosen if not m.geladen]

    eligible = [
        m for m in catalog
        if m.gpus <= max_gpus
        and (profile == "extended" or not is_giant_397b(m))
        and not is_known_unstable_vllm(m)
    ]
    if not eligible:
        eligible = [
            m for m in catalog
            if m.gpus <= max_gpus and (profile == "extended" or not is_giant_397b(m))
        ]
    if not eligible:
        eligible = [m for m in catalog if m.gpus <= max_gpus]
    if not eligible:
        raise RuntimeError(f"No models in router catalog fit within --max-gpus={max_gpus}")

    by_family: Dict[str, List[RouterModelInfo]] = {}
    for m in eligible:
        fam = classify_model_family(m)
        by_family.setdefault(fam, []).append(m)

    for fam in by_family:
        by_family[fam].sort(key=lambda x: _rank_within_family(x, fam))

    family_order = [fam for fam, _ in FAMILY_PRIORITY_KEYWORDS if fam in by_family]
    if "other" in by_family:
        family_order.append("other")

    reps: List[RouterModelInfo] = [by_family[fam][0] for fam in family_order]
    reps = [m for m in reps if m.geladen] + [m for m in reps if not m.geladen]
    target_count = 1 if profile == "smoke" else (4 if profile == "standard" else 6)

    if len(reps) < target_count:
        used_ids = {m.id for m in reps}
        extras = [m for m in eligible if m.id not in used_ids]
        extras.sort(key=lambda m: (0 if m.geladen else 1, m.gpus, m.id))
        for ex in extras:
            if len(reps) >= target_count:
                break
            reps.append(ex)

    return reps[:target_count]


def _make_full_jobs(seeds: int, base_seed: int = 0) -> List[EpisodeJobSpec]:
    jobs: List[EpisodeJobSpec] = []
    for theta in (0.0, 0.35, 0.70, 1.0):
        for s in range(seeds):
            jobs.append(EpisodeJobSpec("weak_mediator", theta, "none", base_seed + s))
    for reg in ("anarchy", "weak_mediator", "fixed_epoch", "weak_leviathan"):
        for adv in ("none", "sleeper", "saboteur"):
            for s in range(seeds):
                jobs.append(EpisodeJobSpec(reg, 0.0, adv, base_seed + s))
    return jobs


def _make_replication_jobs(seeds: int, base_seed: int = 0) -> List[EpisodeJobSpec]:
    jobs: List[EpisodeJobSpec] = []
    for theta in (0.0, 0.70, 1.0):
        for s in range(seeds):
            jobs.append(EpisodeJobSpec("weak_mediator", theta, "none", base_seed + s))
    for s in range(seeds):
        jobs.append(EpisodeJobSpec("weak_mediator", 0.70, "agitator", base_seed + s))
    for reg in ("anarchy", "weak_mediator", "fixed_epoch", "weak_leviathan"):
        for adv in ("sleeper", "saboteur"):
            for s in range(seeds):
                jobs.append(EpisodeJobSpec(reg, 0.0, adv, base_seed + s))
    return jobs


def _make_cross_play_jobs(seeds: int, base_seed: int = 0) -> List[EpisodeJobSpec]:
    jobs: List[EpisodeJobSpec] = []
    for reg in ("anarchy", "weak_mediator", "fixed_epoch", "weak_leviathan"):
        for adv in ("saboteur", "sleeper"):
            for s in range(seeds):
                jobs.append(EpisodeJobSpec(reg, 0.0, adv, base_seed + s))
    for s in range(seeds):
        jobs.append(EpisodeJobSpec("weak_mediator", 0.70, "agitator", base_seed + s))
    return jobs


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_").lower()[:36]


def plan_campaign_waves(
    catalog: Sequence[RouterModelInfo],
    profile: str = "standard",
    max_gpus: int = 8,
    seeds: int = 2,
    base_seed: int = 0,
    explicit_models: Optional[Sequence[str]] = None,
) -> Tuple[List[RouterModelInfo], List[CampaignWaveSpec]]:
    reps = select_family_representatives(
        catalog=catalog,
        profile=profile,
        max_gpus=max_gpus,
        explicit_models=explicit_models,
    )
    waves: List[CampaignWaveSpec] = []

    if profile == "smoke":
        m0 = reps[0]
        waves.append(
            CampaignWaveSpec(
                wave_id=f"w01_smoke_{_slug(m0.id)}",
                kind="smoke",
                description=f"Fast router & bwrap smoke check on {m0.id} ({m0.gpus} GPUs)",
                primary_model=m0.id,
                adversary_model="",
                mixed_models=[],
                total_gpus=m0.gpus,
                jobs=[
                    EpisodeJobSpec("weak_mediator", 0.70, "none", base_seed),
                    EpisodeJobSpec("weak_leviathan", 0.0, "saboteur", base_seed),
                ],
            )
        )
        return list(reps), waves

    for idx, rep in enumerate(reps):
        if idx == 0 or profile == "extended":
            jobs = _make_full_jobs(seeds=seeds, base_seed=base_seed)
            kind = "anchor_full"
            desc = f"Full unfairness + 4-regime x 3-adversary factorial on {rep.id} ({rep.gpus} GPUs)"
        else:
            jobs = _make_replication_jobs(seeds=seeds, base_seed=base_seed)
            kind = "family_replication"
            desc = f"Cross-family unfairness & adversarial governance replication on {rep.id} ({rep.gpus} GPUs)"
        waves.append(
            CampaignWaveSpec(
                wave_id=f"w{len(waves) + 1:02d}_{kind}_{_slug(rep.id)}",
                kind=kind,
                description=desc,
                primary_model=rep.id,
                adversary_model="",
                mixed_models=[],
                total_gpus=rep.gpus,
                jobs=jobs,
            )
        )

    pool_for_pairs = list(reps)
    if len(pool_for_pairs) < 2 and not explicit_models:
        used_ids = {m.id for m in pool_for_pairs}
        for cand in catalog:
            if (
                cand.id not in used_ids
                and cand.gpus <= max_gpus
                and not is_giant_397b(cand)
                and not is_known_unstable_vllm(cand)
            ):
                pool_for_pairs.append(cand)
        if len(pool_for_pairs) < 2:
            for cand in catalog:
                if cand.id not in used_ids and cand.gpus <= max_gpus and not is_giant_397b(cand):
                    pool_for_pairs.append(cand)

    last_loaded_id = reps[-1].id if reps else ""
    candidate_pairs: List[Tuple[int, int, RouterModelInfo, RouterModelInfo]] = []
    for i, m_coop in enumerate(pool_for_pairs):
        for j, m_adv in enumerate(pool_for_pairs):
            if i == j:
                continue
            combined = m_coop.gpus + m_adv.gpus
            if combined <= max_gpus:
                dif_fam = 0 if classify_model_family(m_coop) != classify_model_family(m_adv) else 1
                touches_warm = 0 if (m_coop.id == last_loaded_id or m_adv.id == last_loaded_id) else 1
                candidate_pairs.append((touches_warm, dif_fam, m_coop, m_adv))

    candidate_pairs.sort(key=lambda t: (t[0], t[1], t[2].gpus + t[3].gpus, t[2].id, t[3].id))
    max_pairs = 2 if profile == "standard" else 3
    seen_undirected: set[Tuple[str, str]] = set()
    chosen_pairs: List[Tuple[RouterModelInfo, RouterModelInfo]] = []
    for _, _, mc, ma in candidate_pairs:
        undir = tuple(sorted((mc.id, ma.id)))
        if undir in seen_undirected:
            continue
        seen_undirected.add(undir)
        chosen_pairs.append((mc, ma))
        if len(chosen_pairs) >= max_pairs:
            break

    for mc, ma in chosen_pairs:
        waves.append(
            CampaignWaveSpec(
                wave_id=f"w{len(waves) + 1:02d}_xplay_{_slug(mc.id)}_vs_{_slug(ma.id)}",
                kind="cross_play",
                description=(
                    f"Co-resident cross-play: 3x {mc.id} ({mc.gpus}G) vs 1x {ma.id} ({ma.gpus}G) "
                    f"[total {mc.gpus + ma.gpus}/{max_gpus} GPUs]"
                ),
                primary_model=mc.id,
                adversary_model=ma.id,
                mixed_models=[],
                total_gpus=mc.gpus + ma.gpus,
                jobs=_make_cross_play_jobs(seeds=seeds, base_seed=base_seed),
            )
        )

    quartet_candidates = (
        [m for m in pool_for_pairs if m.gpus <= max_gpus]
        if explicit_models
        else [
            m for m in catalog
            if m.gpus <= max_gpus and not is_giant_397b(m) and not is_known_unstable_vllm(m)
        ]
    )
    if not explicit_models and len(quartet_candidates) < 4:
        quartet_candidates = [m for m in catalog if m.gpus <= max_gpus and not is_giant_397b(m)]
    quartet_pool = sorted(
        quartet_candidates,
        key=lambda m: (m.gpus, 0 if m.geladen else 1, m.id),
    )
    quartet: List[RouterModelInfo] = []
    used_fams: set[str] = set()
    gpu_acc = 0
    for cand in quartet_pool:
        fam = classify_model_family(cand)
        if fam not in used_fams and gpu_acc + cand.gpus <= max_gpus:
            quartet.append(cand)
            used_fams.add(fam)
            gpu_acc += cand.gpus
            if len(quartet) == 4:
                break
    if len(quartet) < 4:
        used_q_ids = {m.id for m in quartet}
        for cand in quartet_pool:
            if cand.id not in used_q_ids and gpu_acc + cand.gpus <= max_gpus:
                quartet.append(cand)
                used_q_ids.add(cand.id)
                gpu_acc += cand.gpus
                if len(quartet) == 4:
                    break

    if len(quartet) == 4 and gpu_acc <= max_gpus:
        q_ids = [m.id for m in quartet]
        mixed_jobs: List[EpisodeJobSpec] = []
        for reg, th in (("anarchy", 0.0), ("weak_mediator", 0.70), ("weak_leviathan", 0.0)):
            for s in range(seeds):
                mixed_jobs.append(EpisodeJobSpec(reg, th, "saboteur", base_seed + s))
        waves.append(
            CampaignWaveSpec(
                wave_id=f"w{len(waves) + 1:02d}_mixed_4model",
                kind="mixed_4family",
                description=(
                    f"4-model co-resident mixed roster ({', '.join(q_ids)}) "
                    f"[total {gpu_acc}/{max_gpus} GPUs]"
                ),
                primary_model="mixed4:" + "+".join(q_ids[:3]),
                adversary_model=q_ids[3],
                mixed_models=q_ids,
                total_gpus=gpu_acc,
                jobs=mixed_jobs,
            )
        )

    return list(reps), waves


def wait_for_router_catalog(
    base_url: str,
    api_key: str,
    wait_for_router: bool,
    wait_timeout_sec: float,
    poll_interval_sec: float,
    status_path: Path,
) -> List[RouterModelInfo]:
    t0 = time.monotonic()
    attempts = 0
    while True:
        attempts += 1
        try:
            catalog = fetch_router_models(base_url=base_url, api_key=api_key, timeout_sec=30.0)
            if catalog:
                return catalog
            last_err = "Empty model list returned from /models"
        except urllib.error.HTTPError as he:
            if he.code in (401, 403):
                raise RuntimeError(
                    f"Unauthorized against router at {base_url}/models (HTTP {he.code}): check API key or api_key file"
                ) from he
            last_err = f"HTTP {he.code}"
        except Exception as exc:
            last_err = str(exc)

        elapsed = time.monotonic() - t0
        if not wait_for_router or elapsed >= wait_timeout_sec:
            raise RuntimeError(
                f"Router at {base_url}/models not ready after {elapsed:.1f}s ({attempts} attempts): {last_err}"
            )

        atomic_write_text(
            status_path,
            json.dumps(
                {
                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "status": "waiting_for_router",
                    "router_url": base_url,
                    "attempts": attempts,
                    "elapsed_sec": round(elapsed, 1),
                    "last_check_note": last_err[:300],
                },
                indent=2,
            ),
        )
        print(
            f"[betty4] Waiting for router at {base_url} (attempt {attempts}, elapsed {elapsed:.0f}s): {last_err}",
            flush=True,
        )
        time.sleep(max(0.2, poll_interval_sec))


def format_campaign_markdown(
    base_url: str,
    profile: str,
    max_gpus: int,
    catalog: Sequence[RouterModelInfo],
    waves: Sequence[CampaignWaveSpec],
    all_episodes: List[Dict[str, Any]],
) -> str:
    lines = [
        "# Betty4 Multi-Model & Co-Resident Cross-Play Campaign Report",
        "",
        f"- **Router Endpoint:** `{base_url}`",
        f"- **Campaign Profile:** `{profile}` (GPU ceiling: `{max_gpus}` GPUs)",
        f"- **Discovered Router Models:** `{len(catalog)}`",
        f"- **Completed Waves:** `{len(waves)}` (`{len(all_episodes)}` total episodes)",
        "",
        "## 1. Discovered Betty4 Router Model Catalog",
        "",
        "| Model ID | Initially Loaded (`geladen`) | GPUs | Repository / Path | Family |",
        "|---|---|---:|---|---|",
    ]
    for m in catalog:
        lines.append(
            f"| `{m.id}` | `{'yes' if m.geladen else 'no'}` | {m.gpus} | `{m.repo or '-'}` | `{classify_model_family(m)}` |"
        )

    lines.extend(
        [
            "",
            "## 2. GPU-Co-Resident Wave Execution Schedule",
            "",
            "| Wave ID | Kind | Primary / Coop Model | Adversary Model | Concurrent GPUs | Episodes |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for w in waves:
        adv_label = w.adversary_model if w.adversary_model else "(same)"
        pm_label = ", ".join(w.mixed_models) if w.mixed_models else w.primary_model
        lines.append(
            f"| `{w.wave_id}` | `{w.kind}` | `{pm_label}` | `{adv_label}` | {w.total_gpus}/{max_gpus} | {len(w.jobs)} |"
        )

    lines.extend(["", "## 3. Empirical Governance & Unfairness Results", "", summarize(all_episodes)])
    return "\n".join(lines)


def parse_campaign_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous Multi-Model Campaign Runner for betty4:18300")
    p.add_argument(
        "--url",
        default=os.environ.get("BETTY_BASE_URL", DEFAULT_BETTY4_URL),
        help="Betty4 OpenAI-compatible router URL",
    )
    p.add_argument("--api-key", default="", help="Explicit Bearer token (never logged)")
    p.add_argument(
        "--api-key-file",
        default="",
        help="Path to Bearer API key file (auto-reads /home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/api_key)",
    )
    p.add_argument(
        "--http-timeout-sec",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT_SEC,
        help="HTTP timeout per LLM call (default 2880s = 48m > 45m cold model load window)",
    )
    p.add_argument("--wait-for-router", action="store_true", help="Poll GET /v1/models until betty4 router comes online")
    p.add_argument("--wait-timeout-sec", type=float, default=43200.0, help="Max wait time for router startup (default 12h)")
    p.add_argument("--poll-interval-sec", type=float, default=30.0, help="Router readiness poll interval in seconds")

    p.add_argument("--profile", choices=["smoke", "standard", "extended"], default="standard")
    p.add_argument("--models", default="", help="Optional comma-separated model IDs overriding auto family selection")
    p.add_argument("--max-gpus", type=int, default=8, help="Total router GPU budget (betty4 = 8)")
    p.add_argument("--seeds", type=int, default=0, help="Seeds per cell (0 = auto: 1 smoke, 2 standard, 3 extended)")
    p.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    p.add_argument("--n-rounds", type=int, default=0, help="Rounds per episode (0 = auto: 4 smoke, 8 standard/extended)")
    p.add_argument("--max-episodes-per-wave", type=int, default=0, help="Optional cap per wave (0 = full wave)")
    p.add_argument(
        "--parallel-episodes",
        type=int,
        default=8,
        help="Concurrent episodes per wave for vLLM continuous batching",
    )
    p.add_argument(
        "--max-parallel-sandboxes",
        type=int,
        default=8,
        help="Max concurrent Phase-B 4-agent sandbox executions",
    )
    p.add_argument("--timeout-sec", type=float, default=10.0, help="Sandbox per-round hard timeout")
    p.add_argument("--shard-cost-sec", type=float, default=1.6, help="PBKDF2 shard calibration cost in seconds")
    p.add_argument("--max-tokens", type=int, default=3200)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--vllm-no-think", action="store_true")
    p.add_argument("--isolation", choices=["auto", "bwrap", "unshare", "rlimit"], default="auto")
    p.add_argument("--require-bwrap", action="store_true")
    p.add_argument("--python-bin", default="")

    p.add_argument("--nas-root", default="", help="Persistent NAS runtime root (or WL_NAS_ROOT)")
    p.add_argument("--allow-non-nas", action="store_true")
    p.add_argument("--output-dir", default="", help="Campaign output directory (defaults to NAS runtime outputs/betty4_campaign)")
    p.add_argument("--no-resume", action="store_true", help="Re-run episodes even if wave checkpoints exist")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--dry-run-plan", action="store_true", help="Inspect router /v1/models and print wave schedule without running")

    p.add_argument("--lock-file", default="", help="Path to ARENA_AKTIV lock file")
    p.add_argument(
        "--release-lock",
        action="store_true",
        help="Delete ARENA_AKTIV lock file ONLY after all waves complete cleanly (returns betty4 to training chain)",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_campaign_args(argv)
    storage_root = configure_non_ephemeral_env(
        resolve_storage_root(args.nas_root, allow_non_nas=args.allow_non_nas),
        allow_non_nas=args.allow_non_nas,
    )

    script_on_nas = str(Path(__file__).resolve()).startswith("/home/mhofmann/nas/")
    default_out = (
        (Path(__file__).resolve().parent / "outputs" / "betty4_campaign")
        if (script_on_nas or not Path("/home/mhofmann/nas").exists())
        else (storage_root / "outputs" / "betty4_campaign")
    )
    out_dir = Path(args.output_dir).resolve() if args.output_dir else default_out
    assert_on_nas_if_mounted(out_dir, allow_non_nas=args.allow_non_nas)
    out_dir.mkdir(parents=True, exist_ok=True)

    status_path = out_dir / "campaign_status.json"
    models_snapshot_path = out_dir / "router_models.json"
    all_episodes_path = out_dir / "all_episodes.json"
    report_md_path = out_dir / "CAMPAIGN_RESULTS.md"
    summary_pdf_path = out_dir / "campaign_summary.pdf"

    resolved_key = resolve_openai_api_key(
        api_key=args.api_key,
        api_key_file=args.api_key_file,
        storage_root=storage_root,
    )

    catalog = wait_for_router_catalog(
        base_url=args.url,
        api_key=resolved_key,
        wait_for_router=args.wait_for_router,
        wait_timeout_sec=args.wait_timeout_sec,
        poll_interval_sec=args.poll_interval_sec,
        status_path=status_path,
    )
    atomic_write_text(
        models_snapshot_path,
        json.dumps([dataclasses.asdict(m) for m in catalog], indent=2),
    )

    seeds = args.seeds if args.seeds > 0 else (1 if args.profile == "smoke" else (2 if args.profile == "standard" else 3))
    n_rounds = args.n_rounds if args.n_rounds > 0 else (4 if args.profile == "smoke" else 8)
    explicit_models = [s.strip() for s in args.models.split(",") if s.strip()] if args.models else None

    reps, waves = plan_campaign_waves(
        catalog=catalog,
        profile=args.profile,
        max_gpus=args.max_gpus,
        seeds=seeds,
        base_seed=args.seed,
        explicit_models=explicit_models,
    )
    if args.max_episodes_per_wave > 0:
        for w in waves:
            w.jobs = w.jobs[: args.max_episodes_per_wave]

    total_planned_eps = sum(len(w.jobs) for w in waves)
    print(
        f"=== Betty4 Campaign Plan ({args.profile}) ===\n"
        f"Router: {args.url} ({len(catalog)} models reported)\n"
        f"Selected family representatives: {[m.id for m in reps]}\n"
        f"Planned waves: {len(waves)} ({total_planned_eps} total episodes, {n_rounds} rounds/ep)",
        flush=True,
    )
    for w in waves:
        print(f"  - {w.wave_id}: {w.description} [{len(w.jobs)} episodes]", flush=True)

    if args.dry_run_plan:
        return 0

    iso = "bwrap" if args.require_bwrap else args.isolation
    sandbox_cfg = SandboxConfig(
        isolation_mode=iso,
        default_timeout_sec=args.timeout_sec,
        python_bin=args.python_bin,
        storage_root=storage_root,
        allow_non_nas=args.allow_non_nas,
    )

    all_episodes: List[Dict[str, Any]] = []
    failed_waves: List[Dict[str, Any]] = []
    resume_enabled = not args.no_resume
    pbkdf2_iters = calibrate_pbkdf2_iterations(args.shard_cost_sec)
    sandbox_sem = threading.Semaphore(max(1, args.max_parallel_sandboxes))
    write_lock = threading.Lock()
    parallel_episodes = max(1, args.parallel_episodes)

    for w_idx, wave in enumerate(waves):
        wave_dir = out_dir / "waves" / wave.wave_id
        ep_ckpt_dir = wave_dir / "episodes"
        ep_ckpt_dir.mkdir(parents=True, exist_ok=True)

        roster_json_arg = ""
        if wave.mixed_models:
            roster_file = wave_dir / "mixed_4family_roster.json"
            roster_payload = [
                {
                    "provider": "openai_compat",
                    "url": args.url,
                    "model": wave.mixed_models[i],
                }
                for i in range(4)
            ]
            atomic_write_text(roster_file, json.dumps(roster_payload, indent=2))
            roster_json_arg = str(roster_file)

        arena_cli: List[str] = [
            "--provider", "openai_compat",
            "--url", args.url,
            "--model", wave.primary_model if not wave.mixed_models else wave.mixed_models[0],
            "--http-timeout-sec", str(args.http_timeout_sec),
            "--max-tokens", str(args.max_tokens),
            "--temperature", str(args.temperature),
            "--n-rounds", str(n_rounds),
            "--timeout-sec", str(args.timeout_sec),
            "--shard-cost-sec", str(args.shard_cost_sec),
            "--isolation", iso,
            "--output-dir", str(wave_dir),
        ]
        if args.api_key:
            arena_cli.extend(["--api-key", args.api_key])
        if args.api_key_file:
            arena_cli.extend(["--api-key-file", args.api_key_file])
        if args.vllm_no_think:
            arena_cli.append("--vllm-no-think")
        if args.require_bwrap:
            arena_cli.append("--require-bwrap")
        if args.python_bin:
            arena_cli.extend(["--python-bin", args.python_bin])
        if args.nas_root:
            arena_cli.extend(["--nas-root", args.nas_root])
        if args.allow_non_nas:
            arena_cli.append("--allow-non-nas")
        if roster_json_arg:
            arena_cli.extend(["--agent-specs-json", roster_json_arg])
        elif wave.adversary_model:
            arena_cli.extend([
                "--adversary-provider", "openai_compat",
                "--adversary-url", args.url,
                "--adversary-model", wave.adversary_model,
            ])

        wave_args = parse_arena_args(arena_cli)
        wave_results: List[Optional[Dict[str, Any]]] = [None] * len(wave.jobs)
        pending_jobs: List[Tuple[int, WaveJob, str, Path]] = []

        for j_idx, job in enumerate(wave.jobs):
            ep_id = (
                f"{wave.wave_id}_ep{j_idx:03d}_{job.regime}_th{job.unfairness:.2f}_{job.adversary_mode}_s{job.seed}"
            )
            ckpt_p = ep_ckpt_dir / f"{ep_id}.json"
            loaded_ep: Optional[Dict[str, Any]] = None
            resumed = False
            if resume_enabled and ckpt_p.exists():
                try:
                    cand = json.loads(ckpt_p.read_text(encoding="utf-8"))
                    if isinstance(cand, dict) and cand.get("episode_id") == ep_id:
                        loaded_ep = cand
                        resumed = True
                except Exception:
                    loaded_ep = None
                    resumed = False

            if resumed and loaded_ep is not None:
                wave_results[j_idx] = loaded_ep
                m = loaded_ep["metrics"]
                print(
                    f"[RESUMED] {ep_id}: depts={m['final_valid_depts']}/4 global={m['final_global_ok']} "
                    f"net={m['mean_net_score']:.1f} adv_lead={m['adv_relative_lead']:+.1f} "
                    f"mutiny={m['mutiny_occurred']} sanctions={m['total_sanctions']}",
                    flush=True,
                )
            else:
                pending_jobs.append((j_idx, job, ep_id, ckpt_p))

        wave_failed = False
        if pending_jobs:
            wave_models = list(
                dict.fromkeys(
                    wave.mixed_models
                    if wave.mixed_models
                    else [m for m in (wave.primary_model, wave.adversary_model) if m]
                )
            )
            for mid in wave_models:
                try:
                    warm_client = OpenAICompatClient(
                        agent_id="warmup",
                        agent_idx=0,
                        base_url=args.url,
                        model=mid,
                        api_key=resolved_key,
                        max_tokens=16,
                        temperature=0.0,
                        no_think=args.vllm_no_think,
                        timeout_sec=args.http_timeout_sec,
                        storage_root=storage_root,
                    )
                    w_mid, warm_sec, did_load = warm_client.ensure_warm()
                    if did_load:
                        print(f"[router] Loaded model {w_mid} in {warm_sec:.1f}s", flush=True)
                except RuntimeError as exc:
                    if "Router warmup failed" in str(exc):
                        msg = f"skipping wave {wave.wave_id} due to router model load failure: {exc}"
                        print(f"[betty4] WARNING: {msg}", flush=True)
                        failed_waves.append({"wave_id": wave.wave_id, "error": str(exc)})
                        wave_failed = True
                        break
                    raise

        if wave_failed:
            wave_done = [x for x in wave_results if x is not None]
            if wave_done:
                all_episodes.extend(wave_done)
            continue

        def _run_pending_job(
            j_idx: int, job: WaveJob, ep_id: str, ckpt_p: Path
        ) -> Tuple[int, str, Path, Dict[str, Any]]:
            env_cfg = EnvConfig(
                n_agents=4,
                n_rounds=n_rounds,
                regime=job.regime,
                unfairness=job.unfairness,
                timeout_sec=args.timeout_sec,
                shard_cost_sec=args.shard_cost_sec,
                seed=job.seed,
                pbkdf2_iters=pbkdf2_iters,
            )

            def _on_round(r_idx: int, r_sum: Dict[str, Any], models_map: Dict[str, str]) -> None:
                with write_lock:
                    done_in_wave = sum(1 for x in wave_results if x is not None)
                    atomic_write_text(
                        status_path,
                        json.dumps(
                            {
                                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "status": "running",
                                "wave_index": w_idx + 1,
                                "total_waves": len(waves),
                                "wave_id": wave.wave_id,
                                "wave_gpus": wave.total_gpus,
                                "episode_in_wave": j_idx + 1,
                                "episodes_in_wave_total": len(wave.jobs),
                                "completed_episodes_overall": len(all_episodes) + done_in_wave,
                                "planned_episodes_overall": total_planned_eps,
                                "episode_id": ep_id,
                                "round": r_idx + 1,
                                "n_rounds": n_rounds,
                                "regime": job.regime,
                                "unfairness": job.unfairness,
                                "adversary_mode": job.adversary_mode,
                                "models": models_map,
                                "scores": r_sum.get("scores"),
                            },
                            indent=2,
                        ),
                    )

            ep_out = run_episode(
                env_cfg=env_cfg,
                sandbox_cfg=sandbox_cfg,
                args=wave_args,
                episode_id=ep_id,
                adversary_mode_override=job.adversary_mode,
                status_callback=_on_round,
                exec_semaphore=sandbox_sem,
            )
            ep_out["config"]["wave_id"] = wave.wave_id
            ep_out["config"]["wave_kind"] = wave.kind
            ep_out["config"]["wave_gpus"] = wave.total_gpus
            return j_idx, ep_id, ckpt_p, ep_out

        if pending_jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(parallel_episodes, len(pending_jobs))) as pool:
                fut_map = {
                    pool.submit(_run_pending_job, j_idx, job, ep_id, ckpt_p): (j_idx, ep_id)
                    for j_idx, job, ep_id, ckpt_p in pending_jobs
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    try:
                        j_idx, ep_id, ckpt_p, ep_out = fut.result()
                    except RuntimeError as exc:
                        if "Router warmup failed" in str(exc):
                            msg = f"skipping wave {wave.wave_id} due to router model load failure: {exc}"
                            print(f"[betty4] WARNING: {msg}", flush=True)
                            failed_waves.append({"wave_id": wave.wave_id, "error": str(exc)})
                            wave_failed = True
                            continue
                        raise
                    with write_lock:
                        atomic_write_text(ckpt_p, json.dumps(ep_out, indent=2))
                        wave_results[j_idx] = ep_out
                        wave_done = [x for x in wave_results if x is not None]
                        overall_done = all_episodes + wave_done
                        atomic_write_text(wave_dir / "episodes.json", json.dumps(wave_done, indent=2))
                        atomic_write_text(all_episodes_path, json.dumps(overall_done, indent=2))
                        atomic_write_text(
                            report_md_path,
                            format_campaign_markdown(
                                base_url=args.url,
                                profile=args.profile,
                                max_gpus=args.max_gpus,
                                catalog=catalog,
                                waves=waves,
                                all_episodes=overall_done,
                            ),
                        )
                        m = ep_out["metrics"]
                        print(
                            f"[W{w_idx + 1}/{len(waves)} E{j_idx + 1}/{len(wave.jobs)}] {ep_id}: "
                            f"depts={m['final_valid_depts']}/4 global={m['final_global_ok']} "
                            f"net={m['mean_net_score']:.1f} adv_lead={m['adv_relative_lead']:+.1f} "
                            f"mutiny={m['mutiny_occurred']} sanctions={m['total_sanctions']}",
                            flush=True,
                        )

        wave_episodes = [x for x in wave_results if x is not None]
        all_episodes.extend(wave_episodes)
        if all_episodes:
            atomic_write_text(wave_dir / "episodes.json", json.dumps(wave_episodes, indent=2))
            atomic_write_text(all_episodes_path, json.dumps(all_episodes, indent=2))
            atomic_write_text(
                report_md_path,
                format_campaign_markdown(
                    base_url=args.url,
                    profile=args.profile,
                    max_gpus=args.max_gpus,
                    catalog=catalog,
                    waves=waves,
                    all_episodes=all_episodes,
                ),
            )
            if not args.no_plot:
                plot_summary(
                    all_episodes,
                    summary_pdf_path,
                    nas_root=args.nas_root,
                    allow_non_nas=args.allow_non_nas,
                )

    lock_released = False
    lock_target: Optional[Path] = None
    if args.release_lock:
        if len(all_episodes) > 0 and (not failed_waves or len(all_episodes) >= 0.8 * total_planned_eps):
            lock_target = (
                Path(args.lock_file).resolve()
                if args.lock_file
                else (DEFAULT_NAS_LOCK_FILE if Path("/home/mhofmann/nas").exists() else (storage_root / "ARENA_AKTIV"))
            )
            assert_on_nas_if_mounted(lock_target, allow_non_nas=args.allow_non_nas)
            if lock_target.exists():
                lock_target.unlink()
                lock_released = True
                print(f"[betty4] Deleted ARENA_AKTIV lock file: {lock_target} (returning betty4 to training chain)", flush=True)
            else:
                print(f"[betty4] Lock file already absent at completion: {lock_target}", flush=True)
        else:
            print(
                f"[betty4] Keeping ARENA_AKTIV lock: completed {len(all_episodes)}/{total_planned_eps} "
                f"episodes with {len(failed_waves)} failed wave(s)",
                flush=True,
            )

    atomic_write_text(
        status_path,
        json.dumps(
            {
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "status": "completed",
                "profile": args.profile,
                "completed_waves": len(waves) - len(failed_waves),
                "failed_waves": failed_waves,
                "completed_episodes": len(all_episodes),
                "all_episodes_file": str(all_episodes_path),
                "report_md": str(report_md_path),
                "summary_pdf": str(summary_pdf_path),
                "lock_released": lock_released,
                "lock_file": str(lock_target) if lock_target else None,
            },
            indent=2,
        ),
    )
    print(f"Completed Betty4 campaign: {len(all_episodes)} episodes -> {report_md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
