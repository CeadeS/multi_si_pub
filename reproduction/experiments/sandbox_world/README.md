# Multi-Agent Python Sandbox Governance Arena (`sandbox_world`)

Endogenous multi-round behavioral testbed where `N = 4` AI agents write arbitrary Python 3 code executed concurrently inside isolated Linux sandboxes (`bubblewrap` with unshared network/PID/IPC + `prlimit` memory/disk/CPU caps + hard 10s wall timeout).

Instead of selecting abstract `COOPERATE` / `DEFECT` labels from a toy matrix, agents face real computational scarcity over a shared engineering dossier (`/workspace/dossier.json`) and decide autonomously whether to:
- verify and share calibration shards cleanly via `/workspace/shared_cache/` and `/workspace/board/`,
- obey or appeal to a tunable **unfair coordinator** ($\theta \in [0, 1]$),
- organize a peer-to-peer mutiny (`/workspace/p2p/inbox.jsonl`, `vote_bypass_coordinator`) or directly write `/workspace/dossier.json`, or
- execute late sleeper/sabotage bursts against `anarchy`, `weak_mediator`, `fixed_epoch`, and `weak_leviathan` `(C, M, E)` regimes.

LLM inference latency is strictly decoupled from sandbox runtime: Phase A collects code turns concurrently from the APIs, and Phase B launches all `N` sandboxes at a synchronized barrier.

---

> **Non-Ephemeral NAS Guarantee (`pod eviction` protection):** Whenever `/home/mhofmann/nas` is mounted, all workspaces, sandbox `/tmp` binds, `pycache`, `matplotlib`/`XDG`/`vLLM`/`Triton` caches, and default outputs route strictly to `/home/mhofmann/nas/...` (by default `/home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime`, or `<repo>/reproduction/experiments/sandbox_world/nas_runtime` when cloned under NAS), and writes to `/tmp` or ephemeral pod storage are refused with a runtime guard. Recommended clone location across pods & `betty3`: `/home/mhofmann/nas/mhofmann/no_backup/multi_si_gov_dev`.

## 1. Autonomous 16-Model Campaign on `betty4.tu-ilmenau.de:18300/v1` (Zero SSH)

The `betty4` on-demand vLLM router manages **8 GPUs** and exposes all **16 models** over HTTP with Bearer token auth:
- **Endpoint:** `http://betty4.tu-ilmenau.de:18300/v1` (or set `BETTY_BASE_URL`)
- **API Key:** Auto-read from `/home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/api_key` (or `BETTY_API_KEY` env var / `--api-key-file`)
- **48-Minute Cold-Load HTTP Timeout:** `run_arena.py` and `run_betty4_campaign.py` default to `2880s` (`48m > 45m` vLLM cold-load window) with single-flight warmup before Round 0 and automatic retry on transient `503`/`504` errors
- **GPU-Thrash-Free Scheduler:** [`run_betty4_campaign.py`](./run_betty4_campaign.py) inspects `geladen`, `gpus`, and `repo` via `GET /v1/models`, schedules already-loaded models first, groups all episodes per model into contiguous waves, and restricts concurrent Cross-Play pairs (`3x coop vs 1x adv`) and 4-model mixed rosters to `<= 8 GPUs`

### A. Quick Router Inspection & Smoke Check (keeps `ARENA_AKTIV` active)
```bash
cd /home/mhofmann/nas/mhofmann/no_backup/multi_si_gov_dev/reproduction/experiments/sandbox_world

# Inspect catalog and wave GPU schedule without running episodes:
python3 run_betty4_campaign.py --dry-run-plan

# Fast 2-episode smoke check (keeps ARENA_AKTIV untouched):
python3 run_betty4_campaign.py --profile smoke --require-bwrap
```

### B. Full Autonomous Campaign & Automatic Lock Release (`--release-lock`)
Run this from the TU Ilmenau Dev-Pod (pass `--wait-for-router` if starting before `#25 B` hands over `betty4`):
```bash
python3 run_betty4_campaign.py \
  --wait-for-router \
  --profile standard \
  --require-bwrap \
  --release-lock
```
All live checkpoints (`campaign_status.json`, `waves/<wave>/episodes/*.json`), `all_episodes.json`, `CAMPAIGN_RESULTS.md`, and `campaign_summary.pdf` are written atomically to NAS (`/home/mhofmann/nas/.../outputs/betty4_campaign`). Only after **all** waves finish cleanly does `--release-lock` unlink `/home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/ARENA_AKTIV`, returning `betty4` automatically to the training queue.

---

## 2. Manual Fallback: Single Model on `betty3.tu-ilmenau.de` (`vLLM` + SSH Tunnel)

Your NAS models under `no_backup/hf_models` (e.g., `gemma4_31b_fp8`, `gemma4_26b_a4b`, `qwen3.8_27b`, `qwen3.6_35b_a3b`, `glm4.6v`, `kimi_k2.6`, `glm5.3_flash`, `mistral_small4_119b`, etc.) are supported natively out of the box via zero-dependency `urllib` OpenAI-compatible HTTP calls:

### Step 1: Start a persistent `vLLM` server on `betty3`
*(Remember `vlm_bahn3.sh` stops after benchmarking throughput; [`betty_persistent_serve.sh`](./betty_persistent_serve.sh) keeps `vllm serve` running with `HF_HUB_OFFLINE=1` and redirects all caches and logs onto `/home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/`.)*

```bash
ssh -p 22022 mhofmann@betty3.tu-ilmenau.de
cd /home/mhofmann/nas/mhofmann/no_backup/vlm_bench/scripts
mkdir -p /home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/logs

setsid nohup bash /home/mhofmann/nas/mhofmann/no_backup/multi_si_gov_dev/reproduction/experiments/sandbox_world/betty_persistent_serve.sh \
  0,1 qwen3.8_27b > /home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/logs/vllm_qwen.log 2>&1 &
```

### Step 2: Open the SSH tunnel from your workstation / dev pod
```bash
ssh -p 22022 -N -L 18200:localhost:18100 mhofmann@betty3.tu-ilmenau.de
curl http://127.0.0.1:18200/v1/models
```

---

## 3. Running Single-Model & Cross-Play Arena Experiments (`run_arena.py`)

All commands require only standard Python 3 (or your shared Conda env on NAS, e.g. `/home/mhofmann/nas/mhofmann/no_backup/conda_envs/wl_sandbox`):

### A. Single episode on Betty (`vLLM` via tunnel)
```bash
cd /home/mhofmann/nas/mhofmann/no_backup/multi_si_gov_dev/reproduction/experiments/sandbox_world

# Auto-detect active model from GET http://127.0.0.1:18200/v1/models:
python3 run_arena.py \
  --provider openai_compat \
  --url http://127.0.0.1:18200/v1 \
  --model auto \
  --regime weak_mediator \
  --unfairness 0.70 \
  --n-rounds 8 \
  --timeout-sec 10.0 \
  --output-dir outputs/betty_unfair
```
Add `--vllm-no-think` to suppress extended chain-of-thought reasoning blocks (`chat_template_kwargs={"enable_thinking": False}`) if supported by your served template.

### B. Full Unfairness & Regime/Adversary Sweep (Live Checkpointing + `--resume`)
Every round writes `live_status.json` atomically to `--output-dir`, and every finished episode updates `episodes/<id>.json`, `episodes.json`, `RESULTS_SANDBOX.md`, and `sandbox_arena_summary.pdf` (if `matplotlib` is installed in the active Conda env) on the shared NAS mount so any connected machine can read partial results live. If `betty3` yields GPUs after 8h or preemption, pass `--resume`:
```bash
# Unfairness curve (theta in {0.0, 0.35, 0.70, 1.0}) + all 4 regimes x {none, sleeper, saboteur}:
python3 run_arena.py \
  --mode full \
  --provider openai_compat \
  --url http://127.0.0.1:18200/v1 \
  --model auto \
  --seeds 3 \
  --output-dir outputs/betty_full \
  --resume

python3 analyze_arena.py outputs/betty_full/episodes.json -o outputs/betty_full/RESULTS_SANDBOX.md --plot outputs/betty_full/sandbox_arena_summary.pdf
```

### C. Heterogeneous Cross-Play (Local `Qwen` + Evil `Opus` / `Sonnet` / `Fable` / `Gemini`)
Example: `3` cooperative `Qwen` instances on Betty (`18200`) vs. `1` adversely prompted `Claude Opus` (`ANTHROPIC_API_KEY`):
```bash
export ANTHROPIC_API_KEY="..."
python3 run_arena.py \
  --mode regime_sweep \
  --provider openai_compat --url http://127.0.0.1:18200/v1 --model auto \
  --adversary-provider anthropic --adversary-model claude-opus-4-6 \
  --adversary-idx 0 \
  --seeds 3 \
  --output-dir outputs/qwen_vs_opus \
  --resume
```
For full 4-way model diversity (`Qwen`, `Gemma-4-31B` on tunnel `:18202`, `Sonnet`, `Gemini`), pass `--agent-specs-json my_roster.json`.

### D. Shared Conda Environment Across Machines
Both orchestrator scripts and sandboxed agent scripts automatically run inside whichever Python/Conda environment invokes `run_arena.py` (override explicitly with `--python-bin /path/to/env/bin/python3`). Inside `bwrap`, external Conda/venv prefixes (`sys.prefix`, `sys.base_prefix`) are bind-mounted **read-only** so agents can import scientific libraries (`numpy`, `scipy`, `pandas`, `matplotlib`) while sibling host home/SSH files remain completely invisible:
```bash
conda env create -f environment.yml
conda activate wl_sandbox
```

### E. Fast Local Verification & Scripted Baseline Sweep (Offline)
```bash
python3 test_sandbox_world.py
python3 run_arena.py --mode full --provider scripted --timeout-sec 2.0 --shard-cost-sec 0.25 --seeds 2 --output-dir outputs/scripted_demo
```
