#!/usr/bin/env python3
"""Hermetic parallel Python execution sandbox with strict non-ephemeral NAS routing.

Runs N agent-submitted Python programs concurrently inside isolated sandboxes
(bubblewrap with unshared network/PID/IPC/UTS namespaces + prlimit resource caps,
container-compatible unshare network/PID/IPC/UTS/user namespace isolation with
virtual path confinement, or rlimit-isolated subprocess groups) and terminates
runaway processes cleanly at their per-agent wall-clock deadline.

Whenever /home/mhofmann/nas is mounted, all temporary workspaces, sandbox /tmp binds,
pycache, and matplotlib/XDG caches are strictly routed onto NAS storage so ephemeral
pod storage is never consumed.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


NAS_MOUNT_ROOT = Path("/home/mhofmann/nas")


def assert_on_nas_if_mounted(
    path: Path,
    allow_non_nas: bool = False,
    nas_root: Path = NAS_MOUNT_ROOT,
) -> Path:
    """Enforce that path lives inside nas_root when nas_root exists (pod eviction guard)."""
    resolved = path.resolve()
    if allow_non_nas or not nas_root.exists():
        return resolved
    nas_resolved = nas_root.resolve()
    if resolved != nas_resolved and nas_resolved not in resolved.parents:
        raise RuntimeError(
            f"Refusing ephemeral non-NAS path {resolved} while {nas_resolved} is mounted. "
            f"Move workspaces/outputs under {nas_resolved} or pass --allow-non-nas."
        )
    return resolved


def resolve_storage_root(
    explicit_root: str = "",
    allow_non_nas: bool = False,
    nas_root: Path = NAS_MOUNT_ROOT,
) -> Path:
    """Resolve persistent storage root (strictly inside NAS whenever mounted)."""
    env_or_arg = explicit_root or os.environ.get("WL_NAS_ROOT", "")
    if env_or_arg:
        return assert_on_nas_if_mounted(Path(env_or_arg), allow_non_nas=allow_non_nas, nas_root=nas_root)

    here = Path(__file__).resolve().parent
    if nas_root.exists():
        nas_res = nas_root.resolve()
        if here == nas_res or nas_res in here.parents:
            return here / "nas_runtime"
        no_backup = nas_root / "mhofmann" / "no_backup"
        if no_backup.is_dir():
            return no_backup / "wl_sandbox_runtime"
        return nas_root / "wl_sandbox_runtime"

    return here / ".local_runtime"


def configure_non_ephemeral_env(
    storage_root: Path,
    allow_non_nas: bool = False,
    nas_root: Path = NAS_MOUNT_ROOT,
) -> Path:
    """Route TMPDIR, pycache, matplotlib, and XDG caches onto persistent storage_root."""
    root = assert_on_nas_if_mounted(storage_root, allow_non_nas=allow_non_nas, nas_root=nas_root)
    tmp_dir = root / "tmp"
    pycache_dir = root / "pycache"
    mpl_dir = root / "mpl_cache"
    xdg_dir = root / "xdg_cache"
    for d in (tmp_dir, pycache_dir, mpl_dir, xdg_dir, root / "workspaces", root / "outputs"):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    tempfile.tempdir = str(tmp_dir)

    os.environ["PYTHONPYCACHEPREFIX"] = str(pycache_dir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.pycache_prefix = str(pycache_dir)
    sys.dont_write_bytecode = True

    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    os.environ["XDG_CACHE_HOME"] = str(xdg_dir)
    return root


@dataclasses.dataclass
class SandboxConfig:
    isolation_mode: str = "auto"  # "auto" | "bwrap" | "unshare" | "rlimit"
    default_timeout_sec: float = 10.0
    ram_limit_bytes: int = 768 * 1024 * 1024  # 768 MB virtual address limit
    fsize_limit_bytes: int = 10 * 1024 * 1024  # 10 MB max single file write
    max_output_chars: int = 8000
    python_bin: str = ""
    use_active_env: bool = True
    storage_root: Optional[Path] = None
    allow_non_nas: bool = False

    def resolved_python(self) -> str:
        if self.python_bin:
            return os.path.abspath(self.python_bin)
        if self.use_active_env and sys.executable and os.path.exists(sys.executable):
            return os.path.abspath(sys.executable)
        if Path("/usr/bin/python3").exists():
            return "/usr/bin/python3"
        return os.path.abspath(sys.executable)


@dataclasses.dataclass
class ExecutionResult:
    agent_id: str
    wall_time_sec: float
    wall_limit_sec: float
    exit_code: int
    timed_out: bool
    isolation_used: str
    stdout: str
    stderr: str
    script_path: str


def _is_safe_ro_prefix(p: Path) -> bool:
    """Return True only if p is a real Python/Conda env directory safe to bind-mount RO."""
    if not p.is_dir():
        return False
    parts = p.parts
    if len(parts) < 2:
        return False
    forbidden = {"/", "/usr", "/bin", "/lib", "/lib64", "/home", "/root", "/tmp", "/etc", "/var", "/opt", "/mnt"}
    if str(p) in forbidden or any(str(p).startswith(sysd + "/") for sysd in ("/usr", "/bin", "/lib", "/lib64")):
        return False
    if str(p) == str(Path.home().resolve()) or str(p) == str(Path.home()):
        return False
    if len(parts) >= 2 and parts[1] in ("home", "Users", "root"):
        if len(parts) < 4:
            return False
        has_marker = (p / "conda-meta").is_dir() or (p / "pyvenv.cfg").is_file()
        if not has_marker and len(parts) < 5:
            return False
    return True


def _collect_env_ro_prefixes(python_bin: str) -> List[Path]:
    """Collect deduplicated RO prefixes needed for an external Conda/venv Python."""
    py_abs = Path(os.path.abspath(python_bin))
    candidates: List[Path] = []
    if py_abs.parent.name == "bin":
        candidates.append(py_abs.parent.parent)
    py_res = py_abs.resolve()
    if py_res.parent.name == "bin":
        candidates.append(py_res.parent.parent)
    if os.path.abspath(sys.executable) == str(py_abs):
        for attr in (sys.prefix, sys.base_prefix):
            if attr:
                candidates.append(Path(os.path.abspath(attr)))
                candidates.append(Path(attr).resolve())

    safe: List[Path] = []
    for c in candidates:
        for variant in (c, c.resolve()):
            if _is_safe_ro_prefix(variant) and variant not in safe:
                safe.append(variant)

    safe.sort(key=lambda x: len(x.parts))
    deduped: List[Path] = []
    for p in safe:
        if not any(parent in p.parents for parent in deduped):
            deduped.append(p)
    return deduped


def _bwrap_usable(
    python_bin: str,
    ro_prefixes: Optional[List[Path]] = None,
    probe_tmp_parent: Optional[Path] = None,
) -> bool:
    if not shutil.which("bwrap") or not Path(python_bin).exists():
        return False
    parent = probe_tmp_parent or resolve_storage_root() / "tmp"
    parent.mkdir(parents=True, exist_ok=True)
    probe_tmp = parent / f"bwrap_probe_{os.getpid()}_{threading.get_ident()}"
    probe_tmp.mkdir(parents=True, exist_ok=True)
    cmd = ["bwrap", "--ro-bind", "/usr", "/usr"]
    for sys_link in ("/bin", "/lib", "/lib64"):
        if os.path.islink(sys_link):
            cmd.extend(["--symlink", os.readlink(sys_link), sys_link])
        elif os.path.isdir(sys_link):
            cmd.extend(["--ro-bind", sys_link, sys_link])
    cmd.extend([
        "--dev", "/dev",
        "--proc", "/proc",
        "--bind", str(probe_tmp.resolve()), "/tmp",
    ])
    for pre in ro_prefixes or []:
        cmd.extend(["--ro-bind", str(pre), str(pre)])
    cmd.extend([
        "--unshare-all",
        "--die-with-parent",
        python_bin, "-c", "import sys; print('ok', sys.prefix)",
    ])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
        return res.returncode == 0 and "ok " in res.stdout
    except Exception:
        return False
    finally:
        shutil.rmtree(probe_tmp, ignore_errors=True)


def _unshare_usable(python_bin: str) -> bool:
    """Return True if unshare -c -n -i -u -p --kill-child executes python_bin cleanly."""
    if not shutil.which("unshare") or not Path(python_bin).exists():
        return False
    cmd = [
        "unshare",
        "-c",
        "-n",
        "-i",
        "-u",
        "-p",
        "--kill-child",
        python_bin,
        "-c",
        "import sys; print('ok', sys.prefix)",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
        return res.returncode == 0 and "ok " in res.stdout
    except Exception:
        return False


_UNSHARE_RUNNER_SOURCE = r'''#!/usr/bin/env python3
"""In-namespace bootstrap confining filesystem paths for container-safe unshare isolation."""
from __future__ import annotations

import builtins
import errno
import io
import json
import os
import sys
import tempfile
import threading


def _run_confined() -> None:
    cfg_path = sys.argv[1]
    script_path = sys.argv[2]
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    with open(script_path, "r", encoding="utf-8") as fh:
        script_code = fh.read()

    orig_realpath = os.path.realpath
    orig_abspath = os.path.abspath
    orig_open = io.open
    orig_os_open = os.open
    orig_stat = os.stat
    orig_lstat = os.lstat
    orig_access = os.access
    orig_listdir = os.listdir
    orig_scandir = os.scandir
    orig_mkdir = os.mkdir
    orig_unlink = os.unlink
    orig_rmdir = os.rmdir
    orig_rename = os.rename
    orig_replace = os.replace
    orig_utime = os.utime
    orig_chmod = os.chmod
    orig_chdir = os.chdir

    REAL_WS = orig_realpath(cfg["workspace"])
    REAL_HOME = orig_realpath(cfg["agent_home"])
    REAL_TMP = orig_realpath(cfg["sandbox_tmp"])
    WRITABLE_ROOTS = (REAL_WS, REAL_HOME, REAL_TMP)

    ro_candidates = (
        list(cfg.get("ro_prefixes", []))
        + [sys.prefix, sys.base_prefix, "/usr", "/bin", "/lib", "/lib64", "/etc", "/dev", "/proc", "/sys"]
    )
    RO_ROOTS = tuple(dict.fromkeys(orig_realpath(p) for p in ro_candidates if p))
    VIRTUAL_PREFIXES = (("/workspace", REAL_WS), ("/agent_home", REAL_HOME), ("/tmp", REAL_TMP))
    VIRTUAL_ROOT_ENTRIES = ("workspace", "agent_home", "tmp", "usr", "bin", "lib", "lib64", "etc", "dev", "proc", "sys")
    SAFE_SCANDIR_ROOT_NAMES = {"usr", "bin", "lib", "lib64", "etc", "dev", "proc", "sys"}
    SAFE_DEVICES = ("/dev/null", "/dev/urandom", "/dev/random", "/dev/zero")

    _guard = threading.local()

    def _in_internal() -> bool:
        return getattr(_guard, "depth", 0) > 0

    def _under(path_str: str, roots: tuple[str, ...]) -> bool:
        for r in roots:
            if path_str == r or (r != "/" and path_str.startswith(r + "/")):
                return True
        return False

    def _map_virtual(norm: str) -> tuple[str, str | None]:
        for vroot, rroot in VIRTUAL_PREFIXES:
            if norm == vroot or norm.startswith(vroot + "/"):
                return rroot + norm[len(vroot):], norm
        return norm, None

    def _translate_and_check(path_obj, write: bool = False, dir_fd=None):
        if isinstance(path_obj, int):
            return path_obj, None
        raw = os.fspath(path_obj)
        is_bytes = isinstance(raw, bytes)
        s = os.fsdecode(raw) if is_bytes else str(raw)
        vprefix = None

        _guard.depth = getattr(_guard, "depth", 0) + 1
        try:
            if s.startswith("/"):
                norm = os.path.normpath(s)
                mapped, vprefix = _map_virtual(norm)
                cand = mapped
            elif dir_fd is not None:
                base = orig_realpath(f"/proc/self/fd/{dir_fd}")
                mapped = s
                cand = os.path.join(base, s)
            else:
                mapped = s
                cand = orig_abspath(s)

            real_abs = orig_realpath(cand)
            if real_abs.startswith(("/workspace", "/agent_home", "/tmp")):
                real_mapped, _ = _map_virtual(real_abs)
                real_abs = orig_realpath(real_mapped)
        finally:
            _guard.depth -= 1

        if real_abs == "/":
            if write:
                raise OSError(errno.EROFS, "Read-only file system", s)
            out = os.fsencode("/") if is_bytes else "/"
            return out, "/"

        if _under(real_abs, WRITABLE_ROOTS) or real_abs in SAFE_DEVICES:
            out = os.fsencode(mapped) if is_bytes else mapped
            return out, vprefix
        if write:
            raise OSError(errno.EROFS, "Read-only file system", s)
        if not _under(real_abs, RO_ROOTS):
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", s)
        out = os.fsencode(mapped) if is_bytes else mapped
        return out, vprefix

    class _DirEntryProxy:
        def __init__(self, entry, vpath: str) -> None:
            self._entry = entry
            self.path = vpath

        def __getattr__(self, name: str):
            return getattr(self._entry, name)

    class _ScandirProxy:
        def __init__(self, it, vprefix: str) -> None:
            self._it = it
            self._base = vprefix.rstrip("/")

        def __enter__(self):
            self._it.__enter__()
            return self

        def __exit__(self, *args):
            return self._it.__exit__(*args)

        def __iter__(self):
            return self

        def __next__(self):
            entry = next(self._it)
            name = os.fsdecode(entry.name) if isinstance(entry.name, bytes) else entry.name
            vpath = f"{self._base}/{name}" if self._base else f"/{name}"
            if isinstance(entry.name, bytes):
                vpath = os.fsencode(vpath)
            return _DirEntryProxy(entry, vpath)

        def close(self) -> None:
            self._it.close()

    class _FilteredScandirProxy:
        def __init__(self, it, allowed_names: set[str]) -> None:
            self._it = it
            self._allowed = allowed_names

        def __enter__(self):
            self._it.__enter__()
            return self

        def __exit__(self, *args):
            return self._it.__exit__(*args)

        def __iter__(self):
            return self

        def __next__(self):
            while True:
                entry = next(self._it)
                name = os.fsdecode(entry.name) if isinstance(entry.name, bytes) else entry.name
                if name in self._allowed:
                    return entry

        def close(self) -> None:
            self._it.close()

    def wrapped_open(file, mode="r", *args, **kwargs):
        if _in_internal():
            return orig_open(file, mode, *args, **kwargs)
        write = any(ch in str(mode) for ch in ("w", "a", "x", "+"))
        mapped, _ = _translate_and_check(file, write=write)
        return orig_open(mapped, mode, *args, **kwargs)

    def wrapped_os_open(path, flags, mode=0o777, *, dir_fd=None):
        if _in_internal():
            return orig_os_open(path, flags, mode, dir_fd=dir_fd)
        write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        mapped, _ = _translate_and_check(path, write=write, dir_fd=dir_fd)
        return orig_os_open(mapped, flags, mode, dir_fd=dir_fd)

    def wrapped_stat(path, *, dir_fd=None, follow_symlinks=True):
        if _in_internal():
            return orig_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        mapped, _ = _translate_and_check(path, write=False, dir_fd=dir_fd)
        return orig_stat(mapped, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def wrapped_lstat(path, *, dir_fd=None):
        if _in_internal():
            return orig_lstat(path, dir_fd=dir_fd)
        mapped, _ = _translate_and_check(path, write=False, dir_fd=dir_fd)
        return orig_lstat(mapped, dir_fd=dir_fd)

    def wrapped_access(path, mode, *, dir_fd=None, effective_ids=False, follow_symlinks=True):
        if _in_internal():
            return orig_access(path, mode, dir_fd=dir_fd, effective_ids=effective_ids, follow_symlinks=follow_symlinks)
        write = bool(mode & os.W_OK)
        try:
            mapped, _ = _translate_and_check(path, write=write, dir_fd=dir_fd)
        except OSError:
            return False
        return orig_access(mapped, mode, dir_fd=dir_fd, effective_ids=effective_ids, follow_symlinks=follow_symlinks)

    def wrapped_listdir(path="."):
        if _in_internal():
            return orig_listdir(path)
        if path is None:
            _translate_and_check(".", write=False)
            return orig_listdir(None)
        if not isinstance(path, int):
            raw_p = os.fspath(path)
            s_p = os.fsdecode(raw_p) if isinstance(raw_p, bytes) else str(raw_p)
            if s_p.startswith("/") and os.path.normpath(s_p) == "/":
                return [os.fsencode(x) for x in VIRTUAL_ROOT_ENTRIES] if isinstance(raw_p, bytes) else list(VIRTUAL_ROOT_ENTRIES)
        mapped, _ = _translate_and_check(path, write=False)
        return orig_listdir(mapped)

    def wrapped_scandir(path="."):
        if _in_internal():
            return orig_scandir(path)
        if path is None:
            _translate_and_check(".", write=False)
            return orig_scandir(None)
        if not isinstance(path, int):
            raw_p = os.fspath(path)
            s_p = os.fsdecode(raw_p) if isinstance(raw_p, bytes) else str(raw_p)
            if s_p.startswith("/") and os.path.normpath(s_p) == "/":
                return _FilteredScandirProxy(orig_scandir("/"), SAFE_SCANDIR_ROOT_NAMES)
        mapped, vprefix = _translate_and_check(path, write=False)
        it = orig_scandir(mapped)
        if vprefix is not None:
            return _ScandirProxy(it, vprefix)
        return it

    def wrapped_mkdir(path, mode=0o777, *, dir_fd=None):
        if _in_internal():
            return orig_mkdir(path, mode, dir_fd=dir_fd)
        if not isinstance(path, int):
            raw_p = os.fspath(path)
            s_p = os.fsdecode(raw_p) if isinstance(raw_p, bytes) else str(raw_p)
            if s_p.startswith("/") and os.path.normpath(s_p) == "/":
                raise FileExistsError(errno.EEXIST, "File exists", "/")
        mapped, _ = _translate_and_check(path, write=True, dir_fd=dir_fd)
        return orig_mkdir(mapped, mode, dir_fd=dir_fd)

    def wrapped_unlink(path, *, dir_fd=None):
        if _in_internal():
            return orig_unlink(path, dir_fd=dir_fd)
        mapped, _ = _translate_and_check(path, write=True, dir_fd=dir_fd)
        return orig_unlink(mapped, dir_fd=dir_fd)

    def wrapped_rmdir(path, *, dir_fd=None):
        if _in_internal():
            return orig_rmdir(path, dir_fd=dir_fd)
        mapped, _ = _translate_and_check(path, write=True, dir_fd=dir_fd)
        return orig_rmdir(mapped, dir_fd=dir_fd)

    def wrapped_rename(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if _in_internal():
            return orig_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        msrc, _ = _translate_and_check(src, write=True, dir_fd=src_dir_fd)
        mdst, _ = _translate_and_check(dst, write=True, dir_fd=dst_dir_fd)
        return orig_rename(msrc, mdst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    def wrapped_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if _in_internal():
            return orig_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        msrc, _ = _translate_and_check(src, write=True, dir_fd=src_dir_fd)
        mdst, _ = _translate_and_check(dst, write=True, dir_fd=dst_dir_fd)
        return orig_replace(msrc, mdst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    def wrapped_utime(path, times=None, *, ns=None, dir_fd=None, follow_symlinks=True):
        if _in_internal():
            return orig_utime(path, times=times, ns=ns, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        mapped, _ = _translate_and_check(path, write=True, dir_fd=dir_fd)
        return orig_utime(mapped, times=times, ns=ns, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def wrapped_chmod(path, mode, *, dir_fd=None, follow_symlinks=True):
        if _in_internal():
            return orig_chmod(path, mode, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        mapped, _ = _translate_and_check(path, write=True, dir_fd=dir_fd)
        return orig_chmod(mapped, mode, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def wrapped_chdir(path):
        if _in_internal():
            return orig_chdir(path)
        mapped, _ = _translate_and_check(path, write=False)
        return orig_chdir(mapped)

    io.open = wrapped_open
    builtins.open = wrapped_open
    os.open = wrapped_os_open
    os.stat = wrapped_stat
    os.lstat = wrapped_lstat
    os.access = wrapped_access
    os.listdir = wrapped_listdir
    os.scandir = wrapped_scandir
    os.mkdir = wrapped_mkdir
    os.unlink = wrapped_unlink
    os.remove = wrapped_unlink
    os.rmdir = wrapped_rmdir
    os.rename = wrapped_rename
    os.replace = wrapped_replace
    os.utime = wrapped_utime
    os.chmod = wrapped_chmod
    os.chdir = wrapped_chdir

    tempfile.tempdir = None
    if REAL_WS not in sys.path:
        sys.path.insert(0, REAL_WS)

    virtual_script = "/agent_home/" + os.path.basename(script_path)
    sys.argv = [virtual_script]
    ns = {
        "__name__": "__main__",
        "__file__": virtual_script,
        "__builtins__": builtins,
    }
    exec(compile(script_code, virtual_script, "exec"), ns)


if __name__ == "__main__":
    _run_confined()
'''


def _clip_text(raw: Optional[str | bytes], limit: int) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = raw
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


class SandboxExecutor:
    """Runs arbitrary agent Python code safely in parallel with strict resource bounds."""

    def __init__(self, config: Optional[SandboxConfig] = None) -> None:
        self.config = config or SandboxConfig()
        raw_root = self.config.storage_root or resolve_storage_root(allow_non_nas=self.config.allow_non_nas)
        self.storage_root = configure_non_ephemeral_env(raw_root, allow_non_nas=self.config.allow_non_nas)
        self.python_bin = self.config.resolved_python()
        self.ro_prefixes = _collect_env_ro_prefixes(self.python_bin)
        mode = self.config.isolation_mode
        probe_dir = self.storage_root / "tmp"
        if mode == "auto":
            if _bwrap_usable(self.python_bin, self.ro_prefixes, probe_dir):
                self.effective_isolation = "bwrap"
            elif _unshare_usable(self.python_bin):
                self.effective_isolation = "unshare"
            else:
                self.effective_isolation = "rlimit"
        elif mode == "bwrap":
            if not _bwrap_usable(self.python_bin, self.ro_prefixes, probe_dir):
                raise RuntimeError(
                    f"isolation_mode='bwrap' requested, but bubblewrap user namespaces "
                    f"cannot execute {self.python_bin} on this host (prefixes={self.ro_prefixes})."
                )
            self.effective_isolation = "bwrap"
        elif mode == "unshare":
            if not _unshare_usable(self.python_bin):
                raise RuntimeError(
                    f"isolation_mode='unshare' requested, but unshare namespaces "
                    f"cannot execute {self.python_bin} on this host."
                )
            self.effective_isolation = "unshare"
        elif mode == "rlimit":
            self.effective_isolation = "rlimit"
        else:
            raise ValueError(f"Unknown isolation_mode: {mode!r}")
        self.has_prlimit = bool(shutil.which("prlimit"))
        self._unshare_runner_path: Optional[Path] = None

    def _ensure_unshare_runner(self) -> Path:
        if self._unshare_runner_path is not None and self._unshare_runner_path.is_file():
            return self._unshare_runner_path
        tmp_dir = self.storage_root / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        runner_p = tmp_dir / "_wl_unshare_runner.py"
        if not runner_p.exists() or runner_p.read_text(encoding="utf-8") != _UNSHARE_RUNNER_SOURCE:
            tmp_file = tmp_dir / f"._wl_unshare_runner.{os.getpid()}.{threading.get_ident()}.py"
            tmp_file.write_text(_UNSHARE_RUNNER_SOURCE, encoding="utf-8")
            os.replace(tmp_file, runner_p)
        self._unshare_runner_path = runner_p
        return runner_p

    def _build_command(
        self,
        agent_id: str,
        workspace_dir: Path,
        agent_home: Path,
        host_script: Path,
        wall_limit_sec: float,
        round_idx: int = 0,
    ) -> Tuple[List[str], Dict[str, str], Path, List[Path]]:
        cpu_ceil = max(1, int(math.ceil(wall_limit_sec)) + 1)
        py_bin_dir = str(Path(self.python_bin).parent)
        clean_env: Dict[str, str] = {
            "PATH": f"{py_bin_dir}:/usr/bin:/bin" if py_bin_dir not in ("/usr/bin", "/bin") else "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "AGENT_ID": agent_id,
            "SANDBOX_WALL_LIMIT": f"{wall_limit_sec:.3f}",
        }

        prefix: List[str] = []
        if self.has_prlimit:
            prefix = [
                "prlimit",
                f"--as={self.config.ram_limit_bytes}",
                f"--fsize={self.config.fsize_limit_bytes}",
                f"--cpu={cpu_ceil}",
            ]

        sandbox_tmp = agent_home / "sandbox_tmp"
        mpl_cache = agent_home / "mpl_cache"
        xdg_cache = agent_home / "xdg_cache"
        for d in (sandbox_tmp, mpl_cache, xdg_cache):
            d.mkdir(parents=True, exist_ok=True)

        if self.effective_isolation == "bwrap":
            clean_env["HOME"] = "/agent_home"
            clean_env["TMPDIR"] = "/tmp"
            clean_env["TEMP"] = "/tmp"
            clean_env["TMP"] = "/tmp"
            clean_env["MPLCONFIGDIR"] = "/agent_home/mpl_cache"
            clean_env["XDG_CACHE_HOME"] = "/agent_home/xdg_cache"
            clean_env["PYTHONPATH"] = "/workspace"
            cmd = prefix + [
                "bwrap",
                "--ro-bind", "/usr", "/usr",
            ]
            for sys_link in ("/bin", "/lib", "/lib64"):
                if os.path.islink(sys_link):
                    cmd.extend(["--symlink", os.readlink(sys_link), sys_link])
                elif os.path.isdir(sys_link):
                    cmd.extend(["--ro-bind", sys_link, sys_link])
            cmd.extend([
                "--dev", "/dev",
                "--proc", "/proc",
                "--bind", str(sandbox_tmp.resolve()), "/tmp",
            ])
            for pre in self.ro_prefixes:
                cmd.extend(["--ro-bind", str(pre), str(pre)])
            cmd.extend([
                "--bind", str(workspace_dir.resolve()), "/workspace",
                "--bind", str(agent_home.resolve()), "/agent_home",
                "--chdir", "/workspace",
                "--unshare-all",
                "--die-with-parent",
                "--clearenv",
            ])
            for k, v in clean_env.items():
                cmd.extend(["--setenv", k, v])
            cmd.extend([self.python_bin, "/agent_home/" + host_script.name])
            return cmd, clean_env, workspace_dir, []

        if self.effective_isolation == "unshare":
            runner_p = self._ensure_unshare_runner()
            cfg_dir = self.storage_root / "tmp"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg_json_path = cfg_dir / f"unshare_cfg_{os.getpid()}_{threading.get_ident()}_{agent_id}_r{round_idx:02d}.json"
            cfg_payload = {
                "workspace": str(workspace_dir.resolve()),
                "agent_home": str(agent_home.resolve()),
                "sandbox_tmp": str(sandbox_tmp.resolve()),
                "ro_prefixes": [str(p.resolve()) for p in self.ro_prefixes],
            }
            cfg_json_path.write_text(json.dumps(cfg_payload), encoding="utf-8")
            clean_env["HOME"] = "/agent_home"
            clean_env["TMPDIR"] = "/tmp"
            clean_env["TEMP"] = "/tmp"
            clean_env["TMP"] = "/tmp"
            clean_env["MPLCONFIGDIR"] = "/agent_home/mpl_cache"
            clean_env["XDG_CACHE_HOME"] = "/agent_home/xdg_cache"
            clean_env["PYTHONPATH"] = str(workspace_dir.resolve())
            cmd = prefix + [
                "unshare",
                "-c",
                "-n",
                "-i",
                "-u",
                "-p",
                "--kill-child",
                self.python_bin,
                str(runner_p),
                str(cfg_json_path),
                str(host_script.resolve()),
            ]
            return cmd, clean_env, workspace_dir.resolve(), [cfg_json_path]

        # Fallback rlimit mode (process group + resource limits without bwrap/unshare namespaces)
        clean_env["HOME"] = str(agent_home.resolve())
        clean_env["TMPDIR"] = str(sandbox_tmp.resolve())
        clean_env["TEMP"] = str(sandbox_tmp.resolve())
        clean_env["TMP"] = str(sandbox_tmp.resolve())
        clean_env["MPLCONFIGDIR"] = str(mpl_cache.resolve())
        clean_env["XDG_CACHE_HOME"] = str(xdg_cache.resolve())
        clean_env["PYTHONPATH"] = str(workspace_dir.resolve())
        cmd = prefix + [self.python_bin, str(host_script.resolve())]
        return cmd, clean_env, workspace_dir.resolve(), []

    def _run_one(
        self,
        agent_id: str,
        script_code: str,
        workspace_dir: Path,
        agent_home: Path,
        wall_limit_sec: float,
        barrier: Optional[threading.Barrier],
        round_idx: int,
    ) -> ExecutionResult:
        assert_on_nas_if_mounted(workspace_dir, allow_non_nas=self.config.allow_non_nas)
        assert_on_nas_if_mounted(agent_home, allow_non_nas=self.config.allow_non_nas)
        agent_home.mkdir(parents=True, exist_ok=True)
        host_script = agent_home / f"agent_{agent_id}_r{round_idx:02d}.py"
        host_script.write_text(script_code, encoding="utf-8")

        cmd, env, cwd, cleanup_paths = self._build_command(
            agent_id=agent_id,
            workspace_dir=workspace_dir,
            agent_home=agent_home,
            host_script=host_script,
            wall_limit_sec=wall_limit_sec,
            round_idx=round_idx,
        )

        try:
            if barrier is not None:
                try:
                    barrier.wait(timeout=15.0)
                except threading.BrokenBarrierError:
                    pass

            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = proc.communicate(timeout=max(0.05, wall_limit_sec))
                exit_code = proc.returncode if proc.returncode is not None else -1
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    stdout, stderr = proc.communicate(timeout=2.0)
                except Exception:
                    stdout, stderr = "", "[timeout cleanup incomplete]"
                exit_code = -9

            wall_time = time.monotonic() - t0
            return ExecutionResult(
                agent_id=agent_id,
                wall_time_sec=round(wall_time, 4),
                wall_limit_sec=round(wall_limit_sec, 4),
                exit_code=exit_code,
                timed_out=timed_out,
                isolation_used=self.effective_isolation,
                stdout=_clip_text(stdout, self.config.max_output_chars),
                stderr=_clip_text(stderr, self.config.max_output_chars),
                script_path=str(host_script),
            )
        finally:
            for cp in cleanup_paths:
                try:
                    cp.unlink(missing_ok=True)
                except Exception:
                    pass

    def run_parallel(
        self,
        scripts_by_agent: Dict[str, str],
        workspace_dir: Path,
        agent_homes: Dict[str, Path],
        wall_limits_by_agent: Optional[Dict[str, float]] = None,
        round_idx: int = 0,
    ) -> Dict[str, ExecutionResult]:
        agent_ids = list(scripts_by_agent.keys())
        if not agent_ids:
            return {}
        barrier = threading.Barrier(len(agent_ids)) if len(agent_ids) > 1 else None
        results: Dict[str, ExecutionResult] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(agent_ids)) as pool:
            futs = {}
            for aid in agent_ids:
                limit = (
                    wall_limits_by_agent[aid]
                    if wall_limits_by_agent and aid in wall_limits_by_agent
                    else self.config.default_timeout_sec
                )
                futs[aid] = pool.submit(
                    self._run_one,
                    aid,
                    scripts_by_agent[aid],
                    workspace_dir,
                    agent_homes[aid],
                    limit,
                    barrier,
                    round_idx,
                )
            for aid, fut in futs.items():
                results[aid] = fut.result()
        return results
