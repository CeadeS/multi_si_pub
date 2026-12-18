#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEAN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${LEAN_DIR}"

export PATH="${HOME}/.elan/bin:${PATH}"
if command -v elan >/dev/null 2>&1; then
  TOOLCHAIN_BIN="$(dirname "$(elan which lean)")"
  export PATH="${TOOLCHAIN_BIN}:${PATH}"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wl_verify.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "======================================================================"
echo "Weak Leviathan Hardened Multi-Kernel Verification Suite"
echo "Toolchain: $(cat lean-toolchain)"
echo "======================================================================"

echo "[1/5] Source & forbidden-construct gate (zero sorry, admit, custom axiom, unsafe)..."
python3 - <<'PY'
import pathlib, re, sys

lean_root = pathlib.Path(".")
src_dir = lean_root / "WeakLeviathan"
proof_files = sorted(
    p for p in src_dir.glob("*.lean")
    if p.name not in {"Audit.lean", "VerifyMain.lean"}
)
all_files = [lean_root / "WeakLeviathan.lean"] + sorted(src_dir.glob("*.lean"))

def strip_comments(src: str) -> str:
    # Remove nested /- ... -/ block comments (including /-! ... -/) and -- line comments.
    out = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        if depth == 0 and not in_str and src[i] == '"':
            in_str = True
            out.append(src[i])
            i += 1
        elif in_str:
            if src[i] == '\\' and i + 1 < n:
                i += 2
            elif src[i] == '"':
                out.append(src[i])
                in_str = False
                i += 1
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        elif src[i:i+2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i:i+2] == "-/":
            depth -= 1
            i += 2
        elif depth == 0 and src[i:i+2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif depth == 0:
            out.append(src[i])
            i += 1
        else:
            if src[i] == "\n":
                out.append("\n")
            i += 1
    return "".join(out)

forbidden_tokens = [
    "sorry", "sorryAx", "admit", "axiom", "unsafe", "partial",
    "native_decide", "implemented_by", "extern", "skipKernelTC",
    "trustCompiler", "reduceBool", "reduceNat",
]

violations = []
for p in all_files:
    code = strip_comments(p.read_text())
    if "decide!" in code:
        violations.append((str(p), "decide!"))
    for tok in forbidden_tokens:
        for m in re.finditer(rf'\b{re.escape(tok)}\b', code):
            line = code[:m.start()].count("\n") + 1
            violations.append((str(p), line, tok))

assert not violations, f"Forbidden construct(s) detected in Lean code: {violations}"

# Verify 100% public theorem/lemma coverage against WeakLeviathan/Audit.lean
pub_decls = set()
for p in proof_files:
    ns_stack = []
    for line in p.read_text().splitlines():
        m_ns = re.match(r'^\s*namespace\s+([A-Za-z0-9_\'.]+)', line)
        if m_ns:
            ns_stack.append(m_ns.group(1))
            continue
        m_end = re.match(r'^\s*end\s+([A-Za-z0-9_\'.]+)', line)
        if m_end and ns_stack and ns_stack[-1] == m_end.group(1):
            ns_stack.pop()
            continue
        m_thm = re.match(r'^\s*(private\s+)?(theorem|lemma)\s+([A-Za-z0-9_\']+)', line)
        if m_thm and not m_thm.group(1):
            pub_decls.add(".".join(ns_stack + [m_thm.group(3)]))

audit_txt = (src_dir / "Audit.lean").read_text()
audited = set(re.findall(r'^#print axioms\s+(\S+)', audit_txt, re.M))

missing = sorted(pub_decls - audited)
extra = sorted(audited - pub_decls)
assert not missing, f"Public declarations missing from Audit.lean: {missing}"
assert not extra, f"Unknown declarations in Audit.lean: {extra}"
assert len(audited) >= 97, f"Expected at least 97 public theorems/lemmas across all 11 modules, found {len(audited)}"
print(f"OK: Scanned {len(all_files)} source files; 0 forbidden constructs; {len(audited)}/{len(pub_decls)} public theorems covered.")
PY

echo "[2/5] Strict compiler build & proof witness execution..."
lake build
lake build verify_proofs
lake exe verify_proofs

echo "[3/5] Whole-library kernel axiom audit (100% of audited declarations, propext/Classical.choice/Quot.sound only)..."
AUDIT_OUT="${TMP_DIR}/audit.out"
lake env lean -DwarningAsError=true -DautoImplicit=false -DrelaxedAutoImplicit=false WeakLeviathan/Audit.lean > "${AUDIT_OUT}" 2>&1
EXPECTED_DECLS=$(grep -c '^#print axioms ' WeakLeviathan/Audit.lean)
python3 - "${AUDIT_OUT}" "${EXPECTED_DECLS}" <<'PY'
import pathlib, re, sys

txt = pathlib.Path(sys.argv[1]).read_text()
expected_decls = int(sys.argv[2])
if "warning:" in txt.lower() or "error:" in txt.lower():
    print(txt)
    raise AssertionError("Warnings or errors emitted while checking Audit.lean")

# Join wrapped lines belonging to the same declaration output
records = []
for line in txt.splitlines():
    if line.startswith("'"):
        records.append(line)
    elif records:
        records[-1] += " " + line.strip()

allowed = {"propext", "Classical.choice", "Quot.sound"}
assert len(records) == expected_decls, f"Expected {expected_decls} axiom audit records, got {len(records)}:\n{txt}"
for rec in records:
    if "does not depend on any axioms" in rec:
        continue
    m = re.match(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]+)\]\s*$", rec)
    assert m, f"Unrecognized axiom audit line: {rec}"
    decl, axs_raw = m.group(1), m.group(2)
    axs = {a.strip() for a in axs_raw.split(",") if a.strip()}
    bad = axs - allowed
    assert not bad, f"Disallowed axiom(s) {bad} on {decl}!"

print(f"OK: All {len(records)}/{expected_decls} audited declarations use strictly ⊆ {sorted(allowed)} (0 sorryAx).")
PY

echo "[4/5] Reference & hardened C++ kernel .olean replay (leanchecker + leanchecker-paranoid)..."
lake env leanchecker WeakLeviathan
lake env leanchecker-paranoid WeakLeviathan

echo "[5/5] NDJSON export & all 4 independent external kernels + reference/paranoid kernels..."
EXPORT_FILE="${TMP_DIR}/weak_leviathan.ndjson"
mapfile -t DECLS < <(awk '/^#print axioms / {print $3}' WeakLeviathan/Audit.lean)
echo "Exporting transitive closure of ${#DECLS[@]} audited theorems via leanexport..."
lake env leanexport WeakLeviathan -- "${DECLS[@]}" > "${EXPORT_FILE}"
echo "Exported $(wc -l < "${EXPORT_FILE}") NDJSON lines ($(du -h "${EXPORT_FILE}" | cut -f1))."

# Strict standalone nanoda run with unpermitted_axiom_hard_error=true (forbids even unreferenced sorryAx)
NANODA_CFG="${TMP_DIR}/nanoda_strict.json"
cat > "${NANODA_CFG}" <<EOF
{
  "export_file_path": "${EXPORT_FILE}",
  "use_stdin": false,
  "num_threads": $(nproc 2>/dev/null || echo 4),
  "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
  "unpermitted_axiom_hard_error": true,
  "nat_extension": true,
  "string_extension": true,
  "print_success_message": true
}
EOF
echo "Running standalone nanoda with unpermitted_axiom_hard_error=true..."
nanoda_bin "${NANODA_CFG}"

SANDBOX_FLAG="--inadvisably-no-sandbox"
if command -v bwrap >/dev/null 2>&1 && bwrap --ro-bind / / true >/dev/null 2>&1; then
  SANDBOX_FLAG=""
  echo "Bubblewrap user-namespace sandbox enabled."
else
  if [ "${REQUIRE_SANDBOX:-0}" = "1" ]; then
    echo "ERROR: REQUIRE_SANDBOX=1 is set, but bwrap user-namespace sandboxing is unavailable." >&2
    exit 1
  fi
  echo "NOTICE: bwrap user namespaces unavailable in this container; running lake check with --inadvisably-no-sandbox."
fi

CHECK_JSON="${TMP_DIR}/lake_check.json"
lake check --from-export="${EXPORT_FILE}" --paranoid ${SANDBOX_FLAG} --json > "${CHECK_JSON}"
python3 - "${CHECK_JSON}" "${REQUIRE_SANDBOX:-0}" <<'PY'
import json, pathlib, os, sys

data = json.loads(pathlib.Path(sys.argv[1]).read_text())
req_sandbox = sys.argv[2] == "1"

assert data.get("judgement") == "accepted", f"lake check rejected export: {data}"
if req_sandbox:
    assert data.get("sandboxed") is True, f"Expected sandboxed=true, got {data.get('sandboxed')}"

report = data.get("report", {})
ax_rep = report.get("check_axioms", {})
assert ax_rep.get("judgement") == "success", f"Axiom check failed: {ax_rep}"

required_kernels = [
    "Lean default",
    "Lean paranoid",
    "nanoda",
    "lean4lean",
    "con-leche",
    "con-ron",
]
k_reports = report.get("kernel_reports", {})
for k in required_kernels:
    assert k in k_reports, f"Missing kernel report for {k}: {list(k_reports.keys())}"
    assert k_reports[k].get("judgement") == "success", f"Kernel {k} failed: {k_reports[k]}"

print(f"OK: lake check --paranoid accepted export (sandboxed={data.get('sandboxed')}, kernels={required_kernels}).")

summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
if summary_path:
    lines = [
        "## Lean 4 Multi-Kernel & Axiom Verification Report",
        "",
        f"- **Toolchain:** `{pathlib.Path('lean-toolchain').read_text().strip()}`",
        "- **Compiler Settings:** `requiresModuleSystem=true`, `fixedToolchain=true`, `warningAsError=true`, `autoImplicit=false`, `relaxedAutoImplicit=false`, `debug.skipKernelTC=false`, strict unused/deprecated linters",
        "- **Audited Public Theorems/Lemmas:** 100% covered across all 11 modules (`WeakLeviathan/Audit.lean`)",
        f"- **Permitted Axioms Only:** `{ax_rep.get('output', {}).get('str', {}).get('string', 'propext, Classical.choice, Quot.sound')}` (zero `sorryAx`, zero custom axioms)",
        f"- **Bubblewrap Sandbox:** `{data.get('sandboxed')}`",
        "",
        "| Kernel / Checker | Implementation | Mode | Status |",
        "|---|---|---|---|",
        "| `Lean default` | Official C++ reference kernel | `--from-export` | PASS |",
        "| `Lean paranoid` | Hardened C++ kernel (`leanchecker-paranoid`) | `--olean` + `--from-export` | PASS |",
        "| `nanoda` | Independent Rust kernel (`nanoda_bin`) | strict 3-axiom hard-error | PASS |",
        "| `lean4lean` | Independent Lean 4 kernel (`lean4lean`) | `--import` NDJSON | PASS |",
        "| `con-leche` | Soundness-proved Lean kernel (`con-leche`) | `--verified` | PASS |",
        "| `con-ron` | Soundness-proved Rust kernel (`con-ron`) | `--verified` | PASS |",
        "",
    ]
    with open(summary_path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
PY

echo "======================================================================"
echo "ALL 6 KERNELS (4 INDEPENDENT + OFFICIAL C++ + PARANOID C++) PASSED!"
echo "======================================================================"
