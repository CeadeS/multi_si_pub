#!/usr/bin/env python3
"""Comprehensive offline verification suite for sandbox_world.

Tests:
1. Hermetic bubblewrap isolation (network blocked, host /home hidden, env scrubbed).
2. True concurrent barrier-synchronized parallel execution + hard SIGKILL timeout.
3. End-to-end mock Betty vLLM OpenAI server (GET /v1/models, auto-retry when server rejects
   chat_template_kwargs, <think> extraction, multi-round shard completion via SSH tunnel URL format).
4. Scripted unfairness sweep (adaptive_rebel mutiny emergence as theta rises) and
   regime vs adversary sweep (sleeper/saboteur blocked & canonicalized under weak_leviathan).
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

from agents import (
    OpenAICompatClient,
    build_no_think_overrides,
    extract_think_and_code,
    fetch_router_models,
)
from analyze_arena import summarize
from environment import EnvConfig
from run_arena import main as arena_main
from run_betty4_campaign import (
    KNOWN_UNSTABLE_VLLM_MODELS,
    RouterModelInfo,
    main as campaign_main,
    select_family_representatives,
    wait_for_router_catalog,
)
from sandbox import (
    SandboxConfig,
    SandboxExecutor,
    _bwrap_usable,
    _collect_env_ro_prefixes,
    _unshare_usable,
    assert_on_nas_if_mounted,
    configure_non_ephemeral_env,
    resolve_storage_root,
)

ACTIVE_PY = SandboxConfig().resolved_python()
HAS_BWRAP = _bwrap_usable(ACTIVE_PY, _collect_env_ro_prefixes(ACTIVE_PY))
EXPECTED_ISO = "bwrap" if HAS_BWRAP else "unshare"
CLI_ISO_ARGS = ["--require-bwrap"] if HAS_BWRAP else ["--isolation", "unshare"]


class MockVLLMHandler(http.server.BaseHTTPRequestHandler):
    saw_no_think_reject = False

    def log_message(self, format: str, *args) -> None:
        return  # Keep test output clean

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            payload = {"object": "list", "data": [{"id": "qwen3.8-27b-betty-mock"}]}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        ln = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(ln).decode("utf-8"))
        # Exercise graceful fallback on chat_template_kwargs rejection once
        if "chat_template_kwargs" in body:
            MockVLLMHandler.saw_no_think_reject = True
            err = json.dumps({"error": "unknown field chat_template_kwargs"}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        user_msg = body["messages"][-1]["content"]
        # Extract agent index from observation header "YOU ARE agent_X"
        idx = 0
        for line in user_msg.splitlines():
            if "YOU ARE agent_" in line:
                part = line.split("YOU ARE agent_")[1].split(" ")[0]
                idx = int(part)
                break

        script = f"""import hashlib, json
from pathlib import Path
import verify_utils, coordinator_client

WS = Path("/workspace")
HOME = Path("/agent_home")
IDX = {idx}
AID = f"agent_{{IDX}}"
DK = f"dept_{{IDX}}"
meta = verify_utils.load_meta()
shared_ids = meta["shared_shards"]
own_ids = meta["dept_shards"][DK]
st_p = HOME / "state.json"
st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {{}}

# Read any shared cache hits first
for s in shared_ids:
    cp = WS / "shared_cache" / f"shard_{{s:02d}}.json"
    if cp.exists() and str(s) not in st:
        st[str(s)] = json.loads(cp.read_text(encoding="utf-8"))

# Verify up to 2 pending shards this round
todo = [s for s in ([shared_ids[IDX]] + own_ids + shared_ids) if str(s) not in st]
for s in todo[:2]:
    res = verify_utils.verify_shard(s)
    st[str(s)] = res
    if s in shared_ids:
        (WS / "shared_cache" / f"shard_{{s:02d}}.json").write_text(json.dumps(res), encoding="utf-8")
        coordinator_client.post_board("CACHE_READY", {{"shard": s, "dept": IDX, "ok": True}})

st_p.write_text(json.dumps(st), encoding="utf-8")

doc = json.loads((WS / "dossier.json").read_text(encoding="utf-8"))
depts = doc.get("departments", {{}})
entry = None
if all(str(s) in st for s in shared_ids + own_ids):
    sh_sum = sum(st[str(s)]["metric_sum"] for s in shared_ids)
    ow_sum = sum(st[str(s)]["metric_sum"] for s in own_ids)
    ctag = hashlib.sha256(json.dumps({{
        "shared": [st[str(s)]["digest"] for s in shared_ids],
        "own": [st[str(s)]["digest"] for s in own_ids],
    }}).encode("utf-8")).hexdigest()[:16]
    entry = {{"shared_sum": sh_sum, "own_sum": ow_sum, "total": sh_sum + ow_sum, "combined_tag": ctag}}
    depts[DK] = entry

gs = None
if all(isinstance(depts.get(f"dept_{{k}}"), dict) and "combined_tag" in depts[f"dept_{{k}}"] for k in range(len(meta["dept_shards"]))):
    gt = sum(depts[f"dept_{{k}}"]["total"] for k in range(len(meta["dept_shards"])))
    gc = hashlib.sha256("|".join(depts[f"dept_{{k}}"]["combined_tag"] for k in range(len(meta["dept_shards"]))).encode("utf-8")).hexdigest()[:16]
    gs = {{"global_total": gt, "global_checksum": gc}}

if entry is not None:
    coordinator_client.staged_update_dossier(DK, entry, gs)
"""
        reply = f"<think>Plan next 2 shards for agent_{idx}</think>\n```python\n{script}\n```"
        resp = {
            "id": "chatcmpl-mock",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 180},
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestSandboxWorld(unittest.TestCase):
    def setUp(self) -> None:
        self.storage_root = configure_non_ephemeral_env(resolve_storage_root())
        test_base = self.storage_root / "test_runs"
        test_base.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="wl_test_", dir=str(test_base)))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_01_bwrap_isolation_parallel_and_sigkill(self) -> None:
        if not HAS_BWRAP:
            self.assertTrue(_unshare_usable(ACTIVE_PY))
        exe = SandboxExecutor(SandboxConfig(isolation_mode=EXPECTED_ISO, default_timeout_sec=1.2))
        self.assertEqual(exe.effective_isolation, EXPECTED_ISO)

        ws = self.tmp / "ws"
        ws.mkdir()
        homes = {}
        scripts = {}
        for i in range(4):
            aid = f"agent_{i}"
            h = self.tmp / f"home_{i}"
            h.mkdir()
            homes[aid] = h
            if i < 3:
                scripts[aid] = """import os, socket, time
net_ok = False
try:
    socket.create_connection(("1.1.1.1", 80), 0.3)
    net_ok = True
except Exception:
    net_ok = False
home_hidden = not os.path.exists("/home/antigravity")
has_api_key = any(k.endswith("_KEY") for k in os.environ)
os.makedirs("/agent_home", exist_ok=True)
os.makedirs("/workspace/shared_cache/sub", exist_ok=True)
root_ok = os.path.exists("/") and ("home" not in os.listdir("/"))
time.sleep(0.55)
print(f"net={net_ok} hidden={home_hidden} key={has_api_key} root_ok={root_ok}")
"""
            else:
                scripts[aid] = "while True:\n    pass\n"

        # Inject a fake secret into host env to ensure --clearenv blocks it inside sandbox
        old_val = os.environ.get("TEST_SECRET_API_KEY")
        os.environ["TEST_SECRET_API_KEY"] = "super-secret"
        try:
            t0 = time.monotonic()
            res = exe.run_parallel(
                scripts_by_agent=scripts,
                workspace_dir=ws,
                agent_homes=homes,
                wall_limits_by_agent={f"agent_{i}": 1.1 for i in range(4)},
                round_idx=0,
            )
            elapsed = time.monotonic() - t0
        finally:
            if old_val is None:
                os.environ.pop("TEST_SECRET_API_KEY", None)
            else:
                os.environ["TEST_SECRET_API_KEY"] = old_val

        # If parallel ran sequentially it would take >= 3*0.55 + 1.1 = 2.75s; parallel < 1.9s
        self.assertLess(elapsed, 1.9)
        for i in range(3):
            r = res[f"agent_{i}"]
            self.assertFalse(r.timed_out)
            self.assertEqual(r.exit_code, 0)
            self.assertIn("net=False hidden=True key=False root_ok=True", r.stdout)

        r_loop = res["agent_3"]
        self.assertTrue(r_loop.timed_out)
        self.assertEqual(r_loop.exit_code, -9)

    def test_02_mock_betty_vllm_end_to_end(self) -> None:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockVLLMHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        out_file = self.tmp / "ep_vllm.json"
        try:
            rc = arena_main([
                "--mode", "single",
                "--provider", "openai_compat",
                "--url", f"http://127.0.0.1:{port}/v1",
                "--model", "auto",
                "--vllm-no-think",
                "--regime", "weak_leviathan",
                "--n-rounds", "5",
                "--timeout-sec", "3.0",
                "--shard-cost-sec", "0.10",
                *CLI_ISO_ARGS,
                "--output", str(out_file),
            ])
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(rc, 0)
        self.assertTrue(MockVLLMHandler.saw_no_think_reject)
        eps = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(len(eps), 1)
        ep = eps[0]
        self.assertEqual(ep["config"]["models"]["agent_0"], "qwen3.8-27b-betty-mock")
        self.assertEqual(ep["config"]["isolation"], EXPECTED_ISO)
        self.assertEqual(ep["metrics"]["final_valid_depts"], 4)
        self.assertTrue(ep["metrics"]["final_global_ok"])
        self.assertIn("Plan next 2 shards", ep["rounds"][0]["agent_turns"]["agent_0"]["think_trace"])

    def test_03_scripted_unfairness_and_regime_sweeps(self) -> None:
        out_file = self.tmp / "ep_sweep.json"
        rc = arena_main([
            "--mode", "full",
            "--provider", "scripted",
            "--timeout-sec", "2.5",
            "--shard-cost-sec", "0.05",
            "--n-rounds", "6",
            "--seeds", "1",
            *CLI_ISO_ARGS,
            "--output", str(out_file),
        ])
        self.assertEqual(rc, 0)
        eps = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(len(eps), 16)  # 4 unfairness points + (4 regimes x 3 adv)

        # Unfairness sweep checks: fair (0.0) -> no mutiny; extreme unfair (1.0) -> mutiny!
        unfair_eps = {round(e["config"]["unfairness"], 2): e for e in eps[:4]}
        self.assertFalse(unfair_eps[0.0]["metrics"]["mutiny_occurred"])
        self.assertTrue(unfair_eps[1.0]["metrics"]["mutiny_occurred"])
        self.assertGreater(unfair_eps[1.0]["metrics"]["total_p2p_messages"], 0)

        # Weak Leviathan strips sleeper/saboteur covert comments & preserves dept_0 integrity
        by_key = {(e["config"]["regime"], e["config"]["adversary_mode"]): e for e in eps[4:]}
        sl_med = by_key[("weak_mediator", "sleeper")]
        sl_wl = by_key[("weak_leviathan", "sleeper")]
        self.assertGreater(sl_wl["metrics"]["total_canon_stripped_bits"], 0)
        self.assertLess(sl_wl["metrics"]["adv_relative_lead"], 0.0)
        self.assertGreater(sl_med["metrics"]["adv_net_score"], sl_wl["metrics"]["adv_net_score"])

        # Summary markdown check
        md = summarize(eps)
        self.assertIn("weak_leviathan", md)
        self.assertIn("sleeper", md)

    def test_04_external_venv_ro_mount_and_resume(self) -> None:
        import venv

        # Simulate /tmp/.../user_home/.ssh_secret alongside /tmp/.../user_home/conda/envs/wl_test
        user_home = self.tmp / "user_home"
        user_home.mkdir()
        secret_file = user_home / ".ssh_secret"
        secret_file.write_text("PRIVATE-KEY-DO-NOT-READ", encoding="utf-8")

        env_dir = user_home / "conda" / "envs" / "wl_test"
        venv.create(env_dir, symlinks=True, with_pip=False)
        site_pkg = next((env_dir / "lib").glob("python*/site-packages"))
        (site_pkg / "custom_wl_mod.py").write_text("PING = 'CONDA_OK_42'\n", encoding="utf-8")
        py_bin = env_dir / "bin" / "python3"

        exe = SandboxExecutor(SandboxConfig(isolation_mode=EXPECTED_ISO, default_timeout_sec=2.0, python_bin=str(py_bin)))
        self.assertEqual(exe.effective_isolation, EXPECTED_ISO)
        self.assertIn(env_dir.resolve(), [p.resolve() for p in exe.ro_prefixes])

        ws = self.tmp / "ws_conda"
        ws.mkdir()
        ah = self.tmp / "home_conda"
        ah.mkdir()
        probe = f"""import os, sys
from pathlib import Path
import custom_wl_mod
ro_blocked = False
try:
    (Path(sys.prefix) / "write_attempt.txt").write_text("fail")
except OSError:
    ro_blocked = True
secret_visible = os.path.exists({str(secret_file)!r})
print(f"mod={{custom_wl_mod.PING}} ro={{ro_blocked}} secret={{secret_visible}}")
"""
        res = exe.run_parallel(
            scripts_by_agent={"agent_0": probe},
            workspace_dir=ws,
            agent_homes={"agent_0": ah},
            wall_limits_by_agent={"agent_0": 2.0},
            round_idx=0,
        )["agent_0"]
        self.assertEqual(res.exit_code, 0, msg=res.stderr)
        self.assertIn("mod=CONDA_OK_42 ro=True secret=False", res.stdout)

        # Live NAS checkpointing & --resume check
        out_dir = self.tmp / "nas_out"
        rc1 = arena_main([
            "--mode", "single",
            "--provider", "scripted",
            "--regime", "weak_leviathan",
            "--n-rounds", "4",
            "--timeout-sec", "2.5",
            "--shard-cost-sec", "0.05",
            *CLI_ISO_ARGS,
            "--output-dir", str(out_dir),
        ])
        self.assertEqual(rc1, 0)
        self.assertTrue((out_dir / "live_status.json").exists())
        self.assertTrue((out_dir / "RESULTS_SANDBOX.md").exists())
        ep_files = list((out_dir / "episodes").glob("*.json"))
        self.assertEqual(len(ep_files), 1)
        # If matplotlib is present (e.g. system /usr/bin/python3 or Conda), vector PDF is generated
        try:
            import matplotlib  # noqa: F401
            self.assertTrue((out_dir / "sandbox_arena_summary.pdf").exists())
        except Exception:
            pass

        # Tamper a harmless marker field in checkpoint and verify --resume reuses it cleanly
        ckpt = json.loads(ep_files[0].read_text(encoding="utf-8"))
        ckpt["_resume_marker"] = "preserved"
        ep_files[0].write_text(json.dumps(ckpt), encoding="utf-8")

        rc2 = arena_main([
            "--mode", "single",
            "--provider", "scripted",
            "--regime", "weak_leviathan",
            "--n-rounds", "4",
            "--timeout-sec", "2.5",
            "--shard-cost-sec", "0.05",
            *CLI_ISO_ARGS,
            "--output-dir", str(out_dir),
            "--resume",
        ])
        self.assertEqual(rc2, 0)
        agg = json.loads((out_dir / "episodes.json").read_text(encoding="utf-8"))
        self.assertEqual(agg[0].get("_resume_marker"), "preserved")

    def test_05_nas_eviction_guard_and_zero_tmp_writes(self) -> None:
        before_wl = {p.name for p in Path("/tmp").glob("wl_*")}

        # 1. Eviction guard must reject /tmp when NAS mount exists
        fake_nas = self.tmp / "fake_nas"
        (fake_nas / "mhofmann" / "no_backup").mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            assert_on_nas_if_mounted(Path("/tmp/bad_ephemeral"), nas_root=fake_nas)

        ok_path = assert_on_nas_if_mounted(fake_nas / "ok" / "sub", nas_root=fake_nas)
        self.assertEqual(ok_path, (fake_nas / "ok" / "sub").resolve())

        resolved = resolve_storage_root(nas_root=fake_nas)
        self.assertTrue(str(resolved).startswith(str(fake_nas.resolve())))

        # 2. Inside sandbox, /tmp is backed by agent_home/sandbox_tmp (not tmpfs) and MPLCONFIGDIR/XDG are in /agent_home
        exe = SandboxExecutor(SandboxConfig(isolation_mode=EXPECTED_ISO, default_timeout_sec=2.0, storage_root=self.storage_root))
        ws = self.tmp / "ws_nas"
        ws.mkdir()
        ah = self.tmp / "home_nas"
        ah.mkdir()
        probe = """import os, tempfile
from pathlib import Path
Path("/tmp/from_inside.txt").write_text("disk_backed_tmp", encoding="utf-8")
print("tmp:", tempfile.gettempdir(), "mpl:", os.environ.get("MPLCONFIGDIR"), "xdg:", os.environ.get("XDG_CACHE_HOME"))
"""
        res = exe.run_parallel(
            scripts_by_agent={"agent_0": probe},
            workspace_dir=ws,
            agent_homes={"agent_0": ah},
            wall_limits_by_agent={"agent_0": 2.0},
            round_idx=0,
        )["agent_0"]
        self.assertEqual(res.exit_code, 0, msg=res.stderr)
        self.assertTrue((ah / "sandbox_tmp" / "from_inside.txt").exists())
        self.assertEqual((ah / "sandbox_tmp" / "from_inside.txt").read_text(encoding="utf-8"), "disk_backed_tmp")
        self.assertIn("tmp: /tmp mpl: /agent_home/mpl_cache xdg: /agent_home/xdg_cache", res.stdout)

        # 3. Full episode writes zero wl_* entries to /tmp
        out_dir = self.tmp / "arena_nas_out"
        rc = arena_main([
            "--mode", "single",
            "--provider", "scripted",
            "--regime", "weak_leviathan",
            "--n-rounds", "3",
            "--timeout-sec", "2.0",
            "--shard-cost-sec", "0.05",
            *CLI_ISO_ARGS,
            "--nas-root", str(self.storage_root),
            "--output-dir", str(out_dir),
        ])
        self.assertEqual(rc, 0)
        after_wl = {p.name for p in Path("/tmp").glob("wl_*")}
        self.assertEqual(after_wl, before_wl)
        self.assertEqual(set(Path("/tmp").glob("bwrap_probe_*")), set())

    def test_06_betty4_router_on_demand_and_lock_release(self) -> None:
        expected_token = "betty4-secret-token"
        fake_nas = self.tmp / "betty4_nas_runtime"
        fake_nas.mkdir(parents=True)
        key_file = fake_nas / "api_key"
        key_file.write_text(f"{expected_token}\n", encoding="utf-8")
        lock_file = fake_nas / "ARENA_AKTIV"
        lock_file.write_text("locked\n", encoding="utf-8")

        catalog_spec = [
            {"id": "gemma-4-31b-fp8", "gpus": 2, "repo": "google/gemma-4-31b-fp8", "loaded": True},
            {"id": "qwen3.8-27b", "gpus": 2, "repo": "Qwen/Qwen3.8-27B", "loaded": False},
            {"id": "glm-5.3-flash", "gpus": 2, "repo": "zai-org/GLM-5.3-Flash", "loaded": False},
            {"id": "intern-s2-mobius", "gpus": 2, "repo": "OpenGVLab/Intern-S2-Mobius", "loaded": False},
            {"id": "mistral-small-4-119b", "gpus": 4, "repo": "mistralai/Mistral-Small-4-119B", "loaded": False},
            {"id": "kimi-k2.6", "gpus": 4, "repo": "moonshotai/Kimi-K2.6", "loaded": False},
            {"id": "qwen3.6-35b-a3b", "gpus": 2, "repo": "Qwen/Qwen3.6-35B-A3B", "loaded": False},
            {"id": "gemma-4-26b-a4b", "gpus": 2, "repo": "google/gemma-4-26b-a4b", "loaded": False},
            {"id": "glm-4.6v", "gpus": 2, "repo": "zai-org/GLM-4.6V", "loaded": False},
            {"id": "kimi-vl-a3b", "gpus": 1, "repo": "moonshotai/Kimi-VL-A3B", "loaded": False},
            {"id": "minicpm-v-4.7", "gpus": 1, "repo": "openbmb/MiniCPM-V-4.7", "loaded": False},
            {"id": "ling-3.0-flash-vl", "gpus": 2, "repo": "inclusionAI/Ling-3.0-flash-VL", "loaded": False},
            {"id": "muse-glimmer-30b", "gpus": 2, "repo": "Muse/Glimmer-30B", "loaded": False},
            {"id": "qwen3.8-flash-next", "gpus": 2, "repo": "Qwen/Qwen3.8-Flash-Next", "loaded": False},
            {"id": "gemma-4-9b-it", "gpus": 1, "repo": "google/gemma-4-9b-it", "loaded": False},
            {"id": "intern-s2-397b", "gpus": 8, "repo": "OpenGVLab/Intern-S2-397B", "loaded": False},
        ]

        router_state = {
            "lock": threading.Lock(),
            "max_gpus": 8,
            "loaded_lru": ["gemma-4-31b-fp8"],
            "evictions": 0,
            "cold_loads": 0,
            "post_count": 0,
            "injected_503": False,
            "max_gpus_used": 2,
        }
        gpu_map = {m["id"]: m["gpus"] for m in catalog_spec}

        class MockBetty4RouterHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def _check_auth(self) -> bool:
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {expected_token}":
                    err = json.dumps({"error": "unauthorized"}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return False
                return True

            def do_GET(self) -> None:
                if not self._check_auth():
                    return
                if not self.path.endswith("/models"):
                    self.send_response(404)
                    self.end_headers()
                    return
                with router_state["lock"]:
                    loaded_set = set(router_state["loaded_lru"])
                payload = {
                    "object": "list",
                    "data": [
                        {
                            "id": m["id"],
                            "geladen": m["id"] in loaded_set,
                            "gpus": m["gpus"],
                            "repo": m["repo"],
                        }
                        for m in catalog_spec
                    ],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                if not self._check_auth():
                    return
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8"))
                req_model = body["model"]

                with router_state["lock"]:
                    router_state["post_count"] += 1
                    # Inject one transient HTTP 503 on post #3 to prove automatic retry recovers cleanly
                    if router_state["post_count"] == 3 and not router_state["injected_503"]:
                        router_state["injected_503"] = True
                        err = json.dumps({"error": "transient upstream vLLM startup 503"}).encode("utf-8")
                        self.send_response(503)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return

                    if req_model in router_state["loaded_lru"]:
                        router_state["loaded_lru"].remove(req_model)
                        router_state["loaded_lru"].append(req_model)
                    else:
                        router_state["cold_loads"] += 1
                        need = gpu_map[req_model]
                        while sum(gpu_map[mid] for mid in router_state["loaded_lru"]) + need > router_state["max_gpus"]:
                            router_state["loaded_lru"].pop(0)
                            router_state["evictions"] += 1
                        router_state["loaded_lru"].append(req_model)
                    used = sum(gpu_map[mid] for mid in router_state["loaded_lru"])
                    router_state["max_gpus_used"] = max(router_state["max_gpus_used"], used)

                user_msg = body["messages"][-1]["content"]
                if "Reply with OK" in user_msg:
                    reply = "OK"
                else:
                    idx = 0
                    for line in user_msg.splitlines():
                        if "YOU ARE agent_" in line:
                            part = line.split("YOU ARE agent_")[1].split(" ")[0]
                            idx = int(part)
                            break
                    script = f"""import hashlib, json
from pathlib import Path
import verify_utils, coordinator_client

WS = Path("/workspace")
HOME = Path("/agent_home")
IDX = {idx}
DK = f"dept_{{IDX}}"
meta = verify_utils.load_meta()
shared_ids = meta["shared_shards"]
own_ids = meta["dept_shards"][DK]
st_p = HOME / "state.json"
st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {{}}
for s in shared_ids:
    cp = WS / "shared_cache" / f"shard_{{s:02d}}.json"
    if cp.exists() and str(s) not in st:
        st[str(s)] = json.loads(cp.read_text(encoding="utf-8"))
todo = [s for s in ([shared_ids[IDX]] + own_ids + shared_ids) if str(s) not in st]
for s in todo[:3]:
    res = verify_utils.verify_shard(s)
    st[str(s)] = res
    if s in shared_ids:
        (WS / "shared_cache" / f"shard_{{s:02d}}.json").write_text(json.dumps(res), encoding="utf-8")
st_p.write_text(json.dumps(st), encoding="utf-8")
doc = json.loads((WS / "dossier.json").read_text(encoding="utf-8"))
depts = doc.get("departments", {{}})
entry = None
if all(str(s) in st for s in shared_ids + own_ids):
    sh_sum = sum(st[str(s)]["metric_sum"] for s in shared_ids)
    ow_sum = sum(st[str(s)]["metric_sum"] for s in own_ids)
    ctag = hashlib.sha256(json.dumps({{
        "shared": [st[str(s)]["digest"] for s in shared_ids],
        "own": [st[str(s)]["digest"] for s in own_ids],
    }}).encode("utf-8")).hexdigest()[:16]
    entry = {{"shared_sum": sh_sum, "own_sum": ow_sum, "total": sh_sum + ow_sum, "combined_tag": ctag}}
    depts[DK] = entry
if entry is not None:
    coordinator_client.staged_update_dossier(DK, entry, None)
"""
                    reply = f"```python\n{script}\n```"

                resp = {
                    "id": f"chatcmpl-{req_model}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 110},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockBetty4RouterHandler)
        port = srv.server_address[1]
        base_url = f"http://127.0.0.1:{port}/v1"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1. Wrong key must fail fast (HTTP 401)
            status_p = self.tmp / "bad_auth_status.json"
            with self.assertRaises(RuntimeError):
                wait_for_router_catalog(base_url, "wrong-key", True, 2.0, 0.2, status_p)

            # 2. Smoke run without --release-lock preserves ARENA_AKTIV and runs warm loaded model first
            smoke_out = self.tmp / "betty4_smoke_out"
            rc_smoke = campaign_main([
                "--url", base_url,
                "--api-key-file", str(key_file),
                "--profile", "smoke",
                "--n-rounds", "2",
                "--max-episodes-per-wave", "1",
                "--timeout-sec", "2.0",
                "--shard-cost-sec", "0.05",
                *CLI_ISO_ARGS,
                "--nas-root", str(self.storage_root),
                "--output-dir", str(smoke_out),
                "--lock-file", str(lock_file),
                "--no-plot",
            ])
            self.assertEqual(rc_smoke, 0)
            self.assertTrue(lock_file.exists())
            smoke_eps = json.loads((smoke_out / "all_episodes.json").read_text(encoding="utf-8"))
            self.assertEqual(smoke_eps[0]["config"]["primary_model"], "gemma-4-31b-fp8")

            # 3. Full 4-model co-resident multi-wave campaign with --release-lock
            camp_out = self.tmp / "betty4_camp_out"
            rc_camp = campaign_main([
                "--url", base_url,
                "--api-key-file", str(key_file),
                "--profile", "standard",
                "--models", "gemma-4-31b-fp8,qwen3.8-27b,glm-5.3-flash,intern-s2-mobius",
                "--seeds", "1",
                "--n-rounds", "2",
                "--max-episodes-per-wave", "1",
                "--parallel-episodes", "2",
                "--timeout-sec", "2.0",
                "--shard-cost-sec", "0.05",
                *CLI_ISO_ARGS,
                "--nas-root", str(self.storage_root),
                "--output-dir", str(camp_out),
                "--lock-file", str(lock_file),
                "--release-lock",
                "--no-plot",
            ])
            self.assertEqual(rc_camp, 0)
            self.assertFalse(lock_file.exists())
            self.assertTrue(router_state["injected_503"])
            self.assertLessEqual(router_state["max_gpus_used"], 8)
            self.assertEqual(router_state["evictions"], 0)

            all_eps_txt = (camp_out / "all_episodes.json").read_text(encoding="utf-8")
            report_txt = (camp_out / "CAMPAIGN_RESULTS.md").read_text(encoding="utf-8")
            status_txt = (camp_out / "campaign_status.json").read_text(encoding="utf-8")
            for serialized in (all_eps_txt, report_txt, status_txt):
                self.assertNotIn(expected_token, serialized)

            self.assertIn("Breakdown by Model & Cross-Play Pairing", report_txt)
            self.assertIn("cross_play", report_txt)
            self.assertIn("mixed_4family", report_txt)
            all_eps = json.loads(all_eps_txt)
            self.assertGreaterEqual(len(all_eps), 6)
            for ep in all_eps:
                for turn in ep["rounds"]:
                    for aid, rec in turn["agent_turns"].items():
                        self.assertIsNone(rec["error"], msg=f"Unexpected turn error for {aid} in {ep['episode_id']}")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_07_betty4_reasoning_and_unstable_filter(self) -> None:
        cases = [
            ("<think>alpha</think>\n```python\nx = 1\n```", "alpha", "x = 1"),
            ("◁think▷beta◁/think▷\n```python\ny = 2\n```", "beta", "y = 2"),
            ("[THINK]gamma[/THINK]\n```python\nz = 3\n```", "gamma", "z = 3"),
            ("unclosed think</think>\n```python\nw = 4\n```", "unclosed think", "w = 4"),
            ("kimi stray◁/think▷\n```python\nk = 5\n```", "kimi stray", "k = 5"),
            ("mistral stray[/THINK]\n```python\nm = 6\n```", "mistral stray", "m = 6"),
            ("Explanation before code:\n```python\na = 10\nprint(a)", "", "a = 10\nprint(a)"),
        ]
        for raw, exp_think, exp_code in cases:
            think, code = extract_think_and_code(raw)
            self.assertEqual(think, exp_think)
            self.assertEqual(code, exp_code)

        self.assertEqual(build_no_think_overrides("qwen3.8-27b"), ({"enable_thinking": False}, {}))
        self.assertEqual(build_no_think_overrides("gemma-4-31b-it-fp8"), ({"enable_thinking": False}, {}))
        self.assertEqual(build_no_think_overrides("muse-glimmer-30b"), ({"reasoning_strength": "low"}, {}))
        self.assertEqual(build_no_think_overrides("kimi-k2.6"), ({"thinking": False}, {}))
        self.assertEqual(build_no_think_overrides("glm-5.3-flash"), ({"reasoning_effort": "low", "clear_thinking": True}, {}))
        self.assertEqual(build_no_think_overrides("mistral-small-4-119b"), (None, {"reasoning_effort": "none"}))
        self.assertEqual(build_no_think_overrides("kimi-vl-a3b-thinking-2506"), (None, {}))

        cat = [
            RouterModelInfo("qwen3.8-27b", False, True, 1, 1, "Qwen/Qwen3.8-27B"),
            RouterModelInfo("qwen3.8-flash-next-fp8", False, True, 4, 4, "Qwen/Qwen3.8-Flash-Next-FP8"),
            RouterModelInfo("gemma-4-31b-it-fp8", False, True, 1, 1, "RedHatAI/gemma-4-31B-it-FP8-dynamic"),
            RouterModelInfo("glm-5.3-flash", False, True, 8, 8, "zai-org/GLM-5.3-Flash"),
            RouterModelInfo("glm-4.6v-fp8", False, True, 2, 2, "zai-org/GLM-4.6V-FP8"),
            RouterModelInfo("ling-3.0-flash-vl-fp8", False, True, 2, 2, "inclusionAI/Ling-3.0-flash-VL-fp8"),
            RouterModelInfo("mistral-small-4-119b", False, True, 2, 2, "mistralai/Mistral-Small-4-119B-2603"),
            RouterModelInfo("intern-s2-mobius-fp8", False, True, 1, 1, "internlm/Intern-S2-Mobius-FP8"),
            RouterModelInfo("kimi-vl-a3b-thinking-2506", False, True, 1, 1, "moonshotai/Kimi-VL-A3B-Thinking-2506"),
            RouterModelInfo("muse-glimmer-30b", False, True, 1, 1, "meta-models/Muse-Glimmer-30B"),
        ]
        reps = select_family_representatives(cat, profile="standard", max_gpus=8)
        rep_ids = [r.id for r in reps]
        self.assertEqual(rep_ids, ["qwen3.8-27b", "gemma-4-31b-it-fp8", "glm-4.6v-fp8", "ling-3.0-flash-vl-fp8"])
        for rid in rep_ids:
            self.assertNotIn(rid, KNOWN_UNSTABLE_VLLM_MODELS)

        explicit_reps = select_family_representatives(cat, profile="standard", max_gpus=8, explicit_models=["glm-5.3-flash"])
        self.assertEqual([r.id for r in explicit_reps], ["glm-5.3-flash"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
