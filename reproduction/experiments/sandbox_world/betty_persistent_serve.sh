#!/usr/bin/env bash
# Persistent offline vLLM launcher for betty3.tu-ilmenau.de with strict /home/mhofmann/nas
# cache and log routing (zero ephemeral /tmp or ~/.cache writes).
#
# Usage on betty3:
#   cd /home/mhofmann/nas/mhofmann/no_backup/vlm_bench/scripts
#   setsid nohup bash /home/mhofmann/nas/mhofmann/no_backup/multi_si_gov_dev/reproduction/experiments/sandbox_world/betty_persistent_serve.sh \
#     0,1 gemma4_31b_fp8 > /home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime/logs/vllm_gemma4.log 2>&1 &
#
# Or preview connection/tunnel commands offline:
#   bash betty_persistent_serve.sh --dry-run 0,1 gemma4_31b_fp8

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 [--dry-run] <gpu_ids_csv> <model_key> [extra vllm serve flags...]" >&2
  echo "Example: $0 0,1 gemma4_31b_fp8 --max-model-len 32768" >&2
  exit 2
fi

GPUS="$1"
MODEL_KEY="$2"
shift 2
EXTRA_ARGS=("$@")

FIRST_GPU="${GPUS%%,*}"
PORT="$((18100 + FIRST_GPU))"
BENCH_SCRIPTS_DIR="${BENCH_SCRIPTS_DIR:-/home/mhofmann/nas/mhofmann/no_backup/vlm_bench/scripts}"
BAHN_SCRIPT="${BENCH_SCRIPTS_DIR}/vlm_bahn3.sh"

NAS_RUNTIME_DIR="${WL_NAS_ROOT:-/home/mhofmann/nas/mhofmann/no_backup/wl_sandbox_runtime}"
if [[ "${NAS_RUNTIME_DIR}" != /home/mhofmann/nas/* ]]; then
  echo "ERROR: NAS_RUNTIME_DIR (${NAS_RUNTIME_DIR}) must reside under /home/mhofmann/nas/ to prevent pod eviction." >&2
  exit 1
fi

export TMPDIR="${NAS_RUNTIME_DIR}/tmp"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export XDG_CACHE_HOME="${NAS_RUNTIME_DIR}/xdg_cache"
export VLLM_CACHE_ROOT="${NAS_RUNTIME_DIR}/vllm_cache"
export VLLM_CONFIG_ROOT="${NAS_RUNTIME_DIR}/vllm_config"
export TORCHINDUCTOR_CACHE_DIR="${NAS_RUNTIME_DIR}/inductor_cache"
export TRITON_CACHE_DIR="${NAS_RUNTIME_DIR}/triton_cache"
export CUDA_CACHE_PATH="${NAS_RUNTIME_DIR}/cuda_cache"
export PYTHONPYCACHEPREFIX="${NAS_RUNTIME_DIR}/pycache"
export PYTHONDONTWRITEBYTECODE=1

LOG_FILE="${NAS_RUNTIME_DIR}/logs/vllm_${MODEL_KEY}_gpu${FIRST_GPU}.log"

echo "=== Betty3 Persistent vLLM Launch Configuration (All Caches on NAS) ==="
echo "GPUs:          ${GPUS} (port ${PORT})"
echo "Model key:     ${MODEL_KEY}"
echo "NAS runtime:   ${NAS_RUNTIME_DIR}"
echo "Suggested log: ${LOG_FILE}"
echo "Tunnel cmd:    ssh -p 22022 -N -L 18200:localhost:${PORT} mhofmann@betty3.tu-ilmenau.de"
echo "Health check:  curl http://127.0.0.1:18200/v1/models"
echo "Sandbox cmd:   python3 run_arena.py --provider openai_compat --url http://127.0.0.1:18200/v1 --model auto"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  exit 0
fi

mkdir -p \
  "${NAS_RUNTIME_DIR}/tmp" \
  "${NAS_RUNTIME_DIR}/logs" \
  "${NAS_RUNTIME_DIR}/xdg_cache" \
  "${NAS_RUNTIME_DIR}/vllm_cache" \
  "${NAS_RUNTIME_DIR}/vllm_config" \
  "${NAS_RUNTIME_DIR}/inductor_cache" \
  "${NAS_RUNTIME_DIR}/triton_cache" \
  "${NAS_RUNTIME_DIR}/cuda_cache" \
  "${NAS_RUNTIME_DIR}/pycache"

if [[ ! -f "${BAHN_SCRIPT}" ]]; then
  echo "ERROR: Expected bench script not found at ${BAHN_SCRIPT}" >&2
  echo "Run this on betty3 or set BENCH_SCRIPTS_DIR=/path/to/vlm_bench/scripts." >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  BUSY_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "${GPUS}" 2>/dev/null | tr -d '[:space:]' || true)
  if [[ -n "${BUSY_PIDS}" ]]; then
    echo "ERROR: Requested GPUs (${GPUS}) already have active compute processes: ${BUSY_PIDS}" >&2
    exit 1
  fi
fi

echo "Inspecting serverargs construction in ${BAHN_SCRIPT}:"
grep -n -E 'serverargs|vllm serve|MODELLE' "${BAHN_SCRIPT}" | head -n 40 || true

MODEL_PATH=$(
  BENCH_DIR="${BENCH_SCRIPTS_DIR}" KEY_ARG="${MODEL_KEY}" python3 - <<'PY'
import importlib.util, os
client_p = os.path.join(os.environ["BENCH_DIR"], "vlm_client.py")
spec = importlib.util.spec_from_file_location("vlm_client", client_p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mapping = getattr(mod, "MODELLE", {})
key = os.environ["KEY_ARG"]
if key not in mapping:
    raise SystemExit(f"Key {key!r} not in MODELLE: {sorted(mapping)}")
entry = mapping[key]
if isinstance(entry, dict):
    print(entry.get("path") or entry.get("model") or entry.get("hf_id") or "")
else:
    print(entry)
PY
)

export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${GPUS}"
TP_SIZE=$(echo "${GPUS}" | awk -F',' '{print NF}')

if [[ -n "${VLLM_SERVERARGS:-}" ]]; then
  echo "Using explicit VLLM_SERVERARGS from environment: ${VLLM_SERVERARGS}"
  # shellcheck disable=SC2086
  exec timeout 8h vllm serve "${MODEL_PATH}" ${VLLM_SERVERARGS} --port "${PORT}" "${EXTRA_ARGS[@]}"
fi

echo "Launching persistent offline vLLM server: model=${MODEL_PATH}, TP=${TP_SIZE}, port=${PORT}"
exec timeout 8h vllm serve "${MODEL_PATH}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --served-model-name "${MODEL_KEY}" \
  "${EXTRA_ARGS[@]}"
