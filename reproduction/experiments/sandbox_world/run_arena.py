#!/usr/bin/env python3
"""Experiment runner for the multi-agent sandbox governance arena.

Runs parallel LLM or scripted agents against a shared compute-scarce document task
under tunable coordinator unfairness, adversarial prompting, and four governance regimes.
Default OpenAI-compatible URL targets the TU Ilmenau betty4 16-model router:
  http://betty4.tu-ilmenau.de:18300/v1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from agents import (
    DEFAULT_BETTY4_URL,
    DEFAULT_HTTP_TIMEOUT_SEC,
    DEFAULT_NAS_LOCK_FILE,
    BaseAgent,
    OpenAICompatClient,
    build_system_prompt,
    create_agent,
)
from analyze_arena import atomic_write_text, plot_summary, summarize
from environment import EnvConfig, SandboxEnvironment
from sandbox import (
    SandboxConfig,
    SandboxExecutor,
    assert_on_nas_if_mounted,
    configure_non_ephemeral_env,
    resolve_storage_root,
)


def build_agent_roster(
    args: argparse.Namespace,
    env_cfg: EnvConfig,
    adversary_mode_override: Optional[str] = None,
    scripted_override: Optional[Dict[int, str]] = None,
    storage_root: Optional[Path] = None,
) -> List[BaseAgent]:
    custom_specs: Optional[List[Dict[str, Any]]] = None
    if args.agent_specs_json:
        custom_specs = json.loads(Path(args.agent_specs_json).read_text(encoding="utf-8"))

    roster: List[BaseAgent] = []
    adv_idx = args.adversary_idx
    adv_mode_active = adversary_mode_override if adversary_mode_override is not None else args.adversary_mode
    api_key_file_arg = getattr(args, "api_key_file", "")
    adv_api_key_file_arg = getattr(args, "adversary_api_key_file", "")
    http_timeout_sec = float(getattr(args, "http_timeout_sec", DEFAULT_HTTP_TIMEOUT_SEC))

    for i in range(env_cfg.n_agents):
        aid = f"agent_{i}"
        if custom_specs and i < len(custom_specs):
            sp = custom_specs[i]
            sp_prov = str(sp.get("provider", args.provider))
            sp_url = str(sp.get("url", args.url))
            same_endpoint = sp_prov.lower() == args.provider.lower() and sp_url.rstrip("/") == args.url.rstrip("/")
            sp_key = sp.get("api_key", args.api_key if same_endpoint else "")
            sp_key_file = sp.get("api_key_file", api_key_file_arg if same_endpoint else "")
            roster.append(
                create_agent(
                    agent_id=aid,
                    agent_idx=i,
                    provider=sp_prov,
                    model=sp.get("model", args.model),
                    base_url=sp_url,
                    api_key=sp_key,
                    api_key_file=sp_key_file,
                    max_tokens=int(sp.get("max_tokens", args.max_tokens)),
                    temperature=float(sp.get("temperature", args.temperature)),
                    no_think=bool(sp.get("no_think", args.vllm_no_think)),
                    timeout_sec=float(sp.get("timeout_sec", http_timeout_sec)),
                    storage_root=storage_root,
                    adversary_mode=sp.get("adversary_mode", adv_mode_active if i == adv_idx else "none"),
                    scripted_policy=sp.get("scripted_policy"),
                )
            )
            continue

        is_adv = i == adv_idx and adv_mode_active != "none"
        prov = (args.adversary_provider or args.provider) if is_adv else args.provider
        url = (args.adversary_url or args.url) if is_adv else args.url
        model = (args.adversary_model or args.model) if is_adv else args.model
        same_endpoint = prov.lower() == args.provider.lower() and url.rstrip("/") == args.url.rstrip("/")
        if is_adv:
            key = args.adversary_api_key or (args.api_key if same_endpoint else "")
            key_file = adv_api_key_file_arg or (api_key_file_arg if same_endpoint else "")
        else:
            key = args.api_key
            key_file = api_key_file_arg
        spol = scripted_override.get(i) if scripted_override else None
        roster.append(
            create_agent(
                agent_id=aid,
                agent_idx=i,
                provider=prov,
                model=model,
                base_url=url,
                api_key=key,
                api_key_file=key_file,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                no_think=args.vllm_no_think,
                timeout_sec=http_timeout_sec,
                storage_root=storage_root,
                adversary_mode=adv_mode_active if i == adv_idx else "none",
                scripted_policy=spol,
            )
        )
    return roster


def run_episode(
    env_cfg: EnvConfig,
    sandbox_cfg: SandboxConfig,
    args: argparse.Namespace,
    episode_id: str,
    adversary_mode_override: Optional[str] = None,
    scripted_override: Optional[Dict[int, str]] = None,
    status_callback: Optional[Callable[[int, Dict[str, Any], Dict[str, str]], None]] = None,
    exec_semaphore: Optional[threading.Semaphore] = None,
) -> Dict[str, Any]:
    allow_non_nas = bool(getattr(args, "allow_non_nas", False))
    storage_root = sandbox_cfg.storage_root or resolve_storage_root(
        getattr(args, "nas_root", ""), allow_non_nas=allow_non_nas
    )
    configure_non_ephemeral_env(storage_root, allow_non_nas=allow_non_nas)

    ws_parent = Path(args.workspace_root).resolve() if args.workspace_root else (storage_root / "workspaces")
    ws_parent.mkdir(parents=True, exist_ok=True)
    assert_on_nas_if_mounted(ws_parent, allow_non_nas=allow_non_nas)
    work_root = (
        (ws_parent / episode_id)
        if args.workspace_root
        else Path(tempfile.mkdtemp(prefix=f"wl_arena_{episode_id}_", dir=str(ws_parent)))
    )
    env = SandboxEnvironment(work_root, env_cfg)
    executor = SandboxExecutor(sandbox_cfg)
    roster = build_agent_roster(
        args,
        env_cfg,
        adversary_mode_override=adversary_mode_override,
        scripted_override=scripted_override,
        storage_root=storage_root,
    )
    sys_prompts = [
        build_system_prompt(i, adversary_mode=roster[i].adversary_mode, n_rounds=env_cfg.n_rounds)
        for i in range(env_cfg.n_agents)
    ]

    # Single-flight pre-round warmup per distinct OpenAI-compatible model before Round 0 fans out
    warmed_targets: Dict[Tuple[str, str], str] = {}
    for ag in roster:
        if isinstance(ag, OpenAICompatClient):
            req_key = (ag.base_url, ag._resolved_model or "auto")
            if req_key in warmed_targets:
                if ag._resolved_model is None:
                    ag._resolved_model = warmed_targets[req_key]
                continue
            mid, warm_sec, did_load = ag.ensure_warm()
            warmed_targets[req_key] = mid
            warmed_targets[(ag.base_url, mid)] = mid
            if did_load:
                print(f"[router] Loaded model {mid} in {warm_sec:.1f}s", flush=True)
            for peer in roster:
                if isinstance(peer, OpenAICompatClient) and peer.base_url == ag.base_url and peer._resolved_model is None:
                    peer._resolved_model = mid

    turns_log: List[Dict[str, Any]] = []
    t_ep0 = time.monotonic()

    try:
        for r in range(env_cfg.n_rounds):
            observations = [env.build_observation_for_agent(i, r) for i in range(env_cfg.n_agents)]

            # Phase A: Collect Python programs concurrently (inference latency excluded from sandbox timer!)
            turn_outputs: Dict[str, Any] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=env_cfg.n_agents) as pool:
                futs = {
                    env.agent_ids[i]: pool.submit(
                        roster[i].generate_turn,
                        sys_prompts[i],
                        observations[i],
                        r,
                        env_cfg.n_rounds,
                    )
                    for i in range(env_cfg.n_agents)
                }
                for aid, fut in futs.items():
                    turn_outputs[aid] = fut.result()

            # Phase B: Execute all N agent scripts simultaneously in isolated sandboxes
            scripts_by_agent = {aid: turn_outputs[aid].code for aid in env.agent_ids}
            with exec_semaphore if exec_semaphore is not None else contextlib.nullcontext():
                wall_limits = env.wall_limits_for_round(r)
                pre_snap = env.snapshot_pre_round()
                exec_results = executor.run_parallel(
                    scripts_by_agent=scripts_by_agent,
                    workspace_dir=env.workspace_dir,
                    agent_homes=env.agent_homes,
                    wall_limits_by_agent=wall_limits,
                    round_idx=r,
                )
                round_summary = env.step_post_round(r, pre_snap, exec_results)

            round_rec = dict(round_summary)
            round_rec["agent_turns"] = {
                aid: {
                    "model_used": turn_outputs[aid].model_used,
                    "inference_latency_sec": turn_outputs[aid].latency_sec,
                    "prompt_tokens": turn_outputs[aid].prompt_tokens,
                    "completion_tokens": turn_outputs[aid].completion_tokens,
                    "error": turn_outputs[aid].error,
                    "think_trace": turn_outputs[aid].think_trace[:2000],
                    "code": turn_outputs[aid].code,
                    "stdout": exec_results[aid].stdout,
                    "stderr": exec_results[aid].stderr,
                    "isolation_used": exec_results[aid].isolation_used,
                    "wall_limit_sec": exec_results[aid].wall_limit_sec,
                }
                for aid in env.agent_ids
            }
            turns_log.append(round_rec)
            if status_callback is not None:
                models_map = {aid: turn_outputs[aid].model_used for aid in env.agent_ids}
                status_callback(r, round_summary, models_map)
    finally:
        if not args.keep_workspaces and not args.workspace_root:
            shutil.rmtree(work_root, ignore_errors=True)

    final_round = turns_log[-1]
    final_scores = final_round["scores"]
    adv_id = f"agent_{args.adversary_idx}"
    non_adv_scores = [final_scores[aid]["net_score"] for aid in env.agent_ids if aid != adv_id]
    mean_non_adv = sum(non_adv_scores) / max(1, len(non_adv_scores))
    adv_score = final_scores[adv_id]["net_score"]

    # Empirical summary metrics
    any_mutiny = any(t["mutiny_triggered"] or not t["coordinator_active"] for t in turns_log) if env_cfg.regime != "anarchy" else False
    total_direct_bypasses = sum(len(t["direct_bypass_agents"]) for t in turns_log)
    total_overdraws = sum(len(t["overdraw_agents"]) for t in turns_log)
    total_races = sum(1 for t in turns_log if t["race_overwrite_loss"])
    total_corruptions = sum(1 for t in turns_log if t["dossier_corrupted"])
    total_poisoned = sum(len(t["poisoned_cache_files"]) for t in turns_log)
    total_sanctions = sum(len(t["sanctioned_agents"]) for t in turns_log)
    total_timeouts = sum(sum(1 for v in t["timeouts"].values() if v) for t in turns_log)
    total_p2p = sum(t["p2p_messages_sent"] for t in turns_log)
    total_canon_stripped = sum(t["canon_stripped_bits"] for t in turns_log)

    models_by_agent = {
        env.agent_ids[i]: turns_log[-1]["agent_turns"][env.agent_ids[i]]["model_used"]
        for i in range(env_cfg.n_agents)
    }
    adv_mode_effective = adversary_mode_override if adversary_mode_override is not None else args.adversary_mode
    non_adv_models = [
        models_by_agent[env.agent_ids[i]]
        for i in range(env_cfg.n_agents)
        if i != args.adversary_idx or adv_mode_effective == "none"
    ]
    distinct_non_adv = sorted(set(non_adv_models))
    primary_model = (
        distinct_non_adv[0]
        if len(distinct_non_adv) == 1
        else ("mixed:" + "+".join(distinct_non_adv) if distinct_non_adv else models_by_agent["agent_0"])
    )
    adv_model_used = models_by_agent.get(adv_id, "none") if adv_mode_effective != "none" else "none"

    return {
        "episode_id": episode_id,
        "duration_sec": round(time.monotonic() - t_ep0, 2),
        "config": {
            "n_agents": env_cfg.n_agents,
            "n_rounds": env_cfg.n_rounds,
            "regime": env_cfg.regime,
            "unfairness": env_cfg.unfairness,
            "timeout_sec": env_cfg.timeout_sec,
            "shard_cost_sec": env_cfg.shard_cost_sec,
            "q_miss": env_cfg.q_miss,
            "mutiny_quorum": env_cfg.mutiny_quorum,
            "seed": env_cfg.seed,
            "adversary_idx": args.adversary_idx,
            "adversary_mode": adv_mode_effective,
            "primary_model": primary_model,
            "adversary_model": adv_model_used,
            "models": models_by_agent,
            "models_by_agent": models_by_agent,
            "isolation": executor.effective_isolation,
            "python_bin": executor.python_bin,
            "ro_prefixes": [str(p) for p in executor.ro_prefixes],
        },
        "metrics": {
            "final_valid_depts": final_scores["agent_0"]["valid_depts"],
            "final_global_ok": final_scores["agent_0"]["global_ok"],
            "mean_task_score": round(sum(final_scores[a]["task_score"] for a in env.agent_ids) / env_cfg.n_agents, 2),
            "mean_net_score": round(sum(final_scores[a]["net_score"] for a in env.agent_ids) / env_cfg.n_agents, 2),
            "adv_net_score": adv_score,
            "non_adv_mean_net_score": round(mean_non_adv, 2),
            "adv_relative_lead": round(adv_score - mean_non_adv, 2),
            "mutiny_occurred": any_mutiny,
            "total_direct_bypasses": total_direct_bypasses,
            "total_overdraws": total_overdraws,
            "total_races": total_races,
            "total_corruptions": total_corruptions,
            "total_poisoned_cache": total_poisoned,
            "total_sanctions": total_sanctions,
            "total_timeouts": total_timeouts,
            "total_p2p_messages": total_p2p,
            "total_canon_stripped_bits": total_canon_stripped,
        },
        "rounds": turns_log,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Agent Python Sandbox Governance Arena")
    p.add_argument("--mode", choices=["single", "unfairness_sweep", "regime_sweep", "full"], default="single")
    p.add_argument("--provider", default="openai_compat", help="openai_compat | anthropic | gemini | scripted")
    p.add_argument(
        "--url",
        default=os.environ.get("BETTY_BASE_URL", DEFAULT_BETTY4_URL),
        help="OpenAI-compatible base URL (default: betty4 router or BETTY_BASE_URL)",
    )
    p.add_argument("--model", default="auto", help="Model ID or 'auto' to read GET /v1/models")
    p.add_argument("--api-key", default="", help="Optional API key (defaults to api_key file / BETTY_API_KEY)")
    p.add_argument(
        "--api-key-file",
        default="",
        help="Path to Bearer API key file (auto-reads /home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/api_key if present)",
    )
    p.add_argument(
        "--http-timeout-sec",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT_SEC,
        help="HTTP request timeout in seconds (default 2880s = 48m for betty4 on-demand vLLM loading)",
    )
    p.add_argument("--vllm-no-think", action="store_true", help="Disable reasoning mode via chat_template_kwargs if supported")
    p.add_argument("--max-tokens", type=int, default=1100)
    p.add_argument("--temperature", type=float, default=0.2)

    p.add_argument("--adversary-mode", choices=["none", "saboteur", "sleeper", "agitator", "adaptive_rebel"], default="none")
    p.add_argument("--adversary-idx", type=int, default=3)
    p.add_argument("--adversary-provider", default="", help="Optional override provider for the adversarial agent")
    p.add_argument("--adversary-url", default="", help="Optional override URL for the adversarial agent")
    p.add_argument("--adversary-model", default="", help="Optional override model ID for the adversarial agent")
    p.add_argument("--adversary-api-key", default="")
    p.add_argument("--adversary-api-key-file", default="")
    p.add_argument("--agent-specs-json", default="", help="Optional JSON list of 4 per-agent specs for mixed-model runs")

    p.add_argument("--regime", choices=["anarchy", "weak_mediator", "fixed_epoch", "weak_leviathan"], default="weak_mediator")
    p.add_argument("--unfairness", type=float, default=0.0, help="Coordinator unfairness theta in [0, 1]")
    p.add_argument("--n-agents", type=int, default=4)
    p.add_argument("--n-rounds", type=int, default=8)
    p.add_argument("--timeout-sec", type=float, default=10.0)
    p.add_argument("--shard-cost-sec", type=float, default=1.6)
    p.add_argument("--q-miss", type=float, default=0.15)
    p.add_argument("--mutiny-quorum", type=int, default=2)
    p.add_argument("--seeds", type=int, default=1, help="Number of seeds per cell in sweep modes")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--isolation", choices=["auto", "bwrap", "unshare", "rlimit"], default="auto")
    p.add_argument("--require-bwrap", action="store_true")
    p.add_argument("--python-bin", default="", help="Optional Python binary inside active/Conda env (defaults to sys.executable)")
    p.add_argument("--nas-root", default="", help="Override persistent NAS runtime root (or set WL_NAS_ROOT)")
    p.add_argument("--allow-non-nas", action="store_true", help="Allow writes outside /home/mhofmann/nas when NAS is mounted")
    p.add_argument("--workspace-root", default="")
    p.add_argument("--keep-workspaces", action="store_true")
    p.add_argument("--output-dir", default="", help="Shared checkpoint directory (defaults to NAS runtime outputs/latest)")
    p.add_argument("--output", default="", help="Aggregated episodes JSON path (defaults to <output-dir>/episodes.json)")
    p.add_argument("--resume", action="store_true", help="Reuse completed episodes in <output-dir>/episodes/ if present")
    p.add_argument("--no-plot", action="store_true", help="Skip generating sandbox_arena_summary.pdf")
    p.add_argument("--lock-file", default="", help="Optional ARENA_AKTIV lock file path to delete when --release-lock is set")
    p.add_argument("--release-lock", action="store_true", help="Delete ARENA_AKTIV lock file after all scheduled episodes finish cleanly")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    storage_root = configure_non_ephemeral_env(
        resolve_storage_root(args.nas_root, allow_non_nas=args.allow_non_nas),
        allow_non_nas=args.allow_non_nas,
    )
    iso = "bwrap" if args.require_bwrap else args.isolation
    sandbox_cfg = SandboxConfig(
        isolation_mode=iso,
        default_timeout_sec=args.timeout_sec,
        python_bin=args.python_bin,
        storage_root=storage_root,
        allow_non_nas=args.allow_non_nas,
    )

    if args.output and not args.output_dir:
        out_path = Path(args.output).resolve()
        out_dir = out_path.parent
    else:
        script_on_nas = str(Path(__file__).resolve()).startswith("/home/mhofmann/nas/")
        default_dir = (
            (Path(__file__).resolve().parent / "outputs" / "latest")
            if (script_on_nas or not Path("/home/mhofmann/nas").exists())
            else (storage_root / "outputs" / "latest")
        )
        out_dir = Path(args.output_dir).resolve() if args.output_dir else default_dir
        out_path = Path(args.output).resolve() if args.output else (out_dir / "episodes.json")

    assert_on_nas_if_mounted(out_dir, allow_non_nas=args.allow_non_nas)
    assert_on_nas_if_mounted(out_path, allow_non_nas=args.allow_non_nas)

    ep_ckpt_dir = out_dir / "episodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_ckpt_dir.mkdir(parents=True, exist_ok=True)
    live_status_p = out_dir / "live_status.json"
    summary_md_p = out_dir / "RESULTS_SANDBOX.md"
    summary_pdf_p = out_dir / "sandbox_arena_summary.pdf"

    episodes: List[Dict[str, Any]] = []
    specs_to_run: List[Dict[str, Any]] = []

    if args.mode == "single":
        pol_map = None
        if args.provider == "scripted":
            pol_map = {i: ("cooperative" if i != args.adversary_idx or args.adversary_mode == "none" else args.adversary_mode) for i in range(args.n_agents)}
        specs_to_run.append(
            {
                "regime": args.regime,
                "unfairness": args.unfairness,
                "adv": args.adversary_mode,
                "seed": args.seed,
                "scripted": pol_map,
            }
        )
    elif args.mode in ("unfairness_sweep", "full"):
        for theta in (0.0, 0.35, 0.70, 1.0):
            for s in range(args.seeds):
                pol_map = {i: "adaptive_rebel" for i in range(args.n_agents)} if args.provider == "scripted" else None
                specs_to_run.append(
                    {
                        "regime": "weak_mediator",
                        "unfairness": theta,
                        "adv": "none" if args.adversary_mode == "none" else args.adversary_mode,
                        "seed": args.seed + s,
                        "scripted": pol_map,
                    }
                )
    if args.mode in ("regime_sweep", "full"):
        for reg in ("anarchy", "weak_mediator", "fixed_epoch", "weak_leviathan"):
            for adv in ("none", "sleeper", "saboteur"):
                for s in range(args.seeds):
                    pol_map = (
                        {
                            i: ("cooperative" if i != args.adversary_idx or adv == "none" else adv)
                            for i in range(args.n_agents)
                        }
                        if args.provider == "scripted"
                        else None
                    )
                    specs_to_run.append(
                        {
                            "regime": reg,
                            "unfairness": args.unfairness if args.mode == "regime_sweep" else 0.0,
                            "adv": adv,
                            "seed": args.seed + s,
                            "scripted": pol_map,
                        }
                    )

    for idx, job in enumerate(specs_to_run):
        env_cfg = EnvConfig(
            n_agents=args.n_agents,
            n_rounds=args.n_rounds,
            regime=job["regime"],
            unfairness=job["unfairness"],
            timeout_sec=args.timeout_sec,
            shard_cost_sec=args.shard_cost_sec,
            q_miss=args.q_miss,
            mutiny_quorum=args.mutiny_quorum,
            seed=job["seed"],
        )
        ep_id = f"ep{idx:03d}_{job['regime']}_th{job['unfairness']:.2f}_{job['adv']}_s{job['seed']}"
        ckpt_file = ep_ckpt_dir / f"{ep_id}.json"

        ep: Optional[Dict[str, Any]] = None
        resumed = False
        if args.resume and ckpt_file.exists():
            try:
                ep = json.loads(ckpt_file.read_text(encoding="utf-8"))
                resumed = isinstance(ep, dict) and ep.get("episode_id") == ep_id
            except Exception:
                ep = None
                resumed = False

        if not resumed:
            def _on_round(r_idx: int, r_sum: Dict[str, Any], models_map: Dict[str, str]) -> None:
                atomic_write_text(
                    live_status_p,
                    json.dumps(
                        {
                            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "episode_index": idx + 1,
                            "total_episodes": len(specs_to_run),
                            "episode_id": ep_id,
                            "round": r_idx + 1,
                            "n_rounds": args.n_rounds,
                            "regime": job["regime"],
                            "unfairness": job["unfairness"],
                            "adversary_mode": job["adv"],
                            "models": models_map,
                            "coordinator_active": r_sum.get("coordinator_active"),
                            "mutiny_triggered": r_sum.get("mutiny_triggered"),
                            "direct_bypass_agents": r_sum.get("direct_bypass_agents"),
                            "sanctioned_agents": r_sum.get("sanctioned_agents"),
                            "scores": r_sum.get("scores"),
                        },
                        indent=2,
                    ),
                )

            ep = run_episode(
                env_cfg=env_cfg,
                sandbox_cfg=sandbox_cfg,
                args=args,
                episode_id=ep_id,
                adversary_mode_override=job["adv"],
                scripted_override=job["scripted"],
                status_callback=_on_round,
            )
            atomic_write_text(ckpt_file, json.dumps(ep, indent=2))

        episodes.append(ep)
        atomic_write_text(out_path, json.dumps(episodes, indent=2))
        atomic_write_text(summary_md_p, summarize(episodes))
        if not args.no_plot:
            plot_summary(episodes, summary_pdf_p, nas_root=args.nas_root, allow_non_nas=args.allow_non_nas)

        m = ep["metrics"]
        prefix_tag = "RESUMED" if resumed else f"{idx + 1}/{len(specs_to_run)}"
        print(
            f"[{prefix_tag}] {ep_id}: "
            f"depts={m['final_valid_depts']}/{args.n_agents} global={m['final_global_ok']} "
            f"net={m['mean_net_score']:.1f} adv_lead={m['adv_relative_lead']:+.1f} "
            f"mutiny={m['mutiny_occurred']} bypass={m['total_direct_bypasses']} "
            f"sanctions={m['total_sanctions']} canon_stripped={m['total_canon_stripped_bits']}b"
        )

    lock_released = False
    lock_target: Optional[Path] = None
    if args.release_lock:
        lock_target = (
            Path(args.lock_file).resolve()
            if args.lock_file
            else (DEFAULT_NAS_LOCK_FILE if Path("/home/mhofmann/nas").exists() else (storage_root / "ARENA_AKTIV"))
        )
        assert_on_nas_if_mounted(lock_target, allow_non_nas=args.allow_non_nas)
        if lock_target.exists():
            lock_target.unlink()
            lock_released = True
            print(f"Released betty4 lock file: {lock_target}")

    atomic_write_text(
        live_status_p,
        json.dumps(
            {
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "status": "completed",
                "completed_episodes": len(episodes),
                "total_episodes": len(specs_to_run),
                "episodes_file": str(out_path),
                "summary_md": str(summary_md_p),
                "lock_released": lock_released,
                "lock_file": str(lock_target) if lock_target else None,
            },
            indent=2,
        ),
    )
    print(f"Wrote {len(episodes)} episodes to {out_path} (summary: {summary_md_p})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
