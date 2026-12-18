import Lake
open Lake DSL

abbrev strictLeanOptions : Array LeanOption := #[
  ⟨`autoImplicit, false⟩,
  ⟨`relaxedAutoImplicit, false⟩,
  ⟨`warningAsError, true⟩,
  ⟨`debug.skipKernelTC, false⟩,
  ⟨`linter.unusedVariables, true⟩,
  ⟨`linter.deprecated, true⟩,
  ⟨`linter.unusedTactic, true⟩,
  ⟨`linter.unreachableTactic, true⟩,
  ⟨`linter.unusedSimpArgs, true⟩,
  ⟨`linter.unnecessarySimpa, true⟩
]

package WeakLeviathan where
  fixedToolchain := true
  requiresModuleSystem := true
  leanOptions := strictLeanOptions

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.37.0"

@[default_target]
lean_lib WeakLeviathan where
  leanOptions := strictLeanOptions

lean_exe verify_proofs where
  root := `WeakLeviathan.VerifyMain
  leanOptions := strictLeanOptions
