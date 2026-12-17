# Lean 4 proofs for TT-sDGMRES

The main entry point for Theorem 3.1 is [`TTsDGMRES.BTTS.tensor_operator`](TTsDGMRES/BTTSOperator.lean). It bounds the spectral norm of the restricted Gram error for a fixed subspace under either (3.7a) or (3.7b). The proof starts from the Gaussian draws used to construct the block tensor-train sketch (BTTS).

## Reproduce the verification

Install [Lean via elan](https://leanprover-community.github.io/get_started.html) and Git. From the root of this repository, run the following commands. The first run downloads the dependencies and the Mathlib cache.

```sh
cd formal/TTsDGMRES
lake exe cache get
lake build
lake env lean -DwarningAsError=true Audit.lean
```

[lean-toolchain](lean-toolchain) selects Lean 4.26.0. [lake-manifest.json](lake-manifest.json) pins Mathlib v4.26.0 and its transitive dependencies. In PowerShell, after fetching the cache, `pwsh -NoProfile -File ./Check.ps1` runs the build, compares the number of declarations against the audit list and runs the audit.

[Audit.lean](Audit.lean) checks the transitive axiom dependencies of the listed theorems and lemmas. It rejects any axiom other than the three shown in the expected summary below, including `sorryAx`. A [verification log](Verification.log) is included.

```text
Checked 290 theorem declarations. Axioms: [propext, Classical.choice, Quot.sound]
```

## Reading the proof

| Manuscript result | Lean declaration |
| --- | --- |
| Embedding conditions and the exact case | [`sufficient` and `theorem31`](TTsDGMRES/BTTSMain.lean) |
| Condition (3.7a), second moment | [`gaussian_eq37a`](TTsDGMRES/BTTSTheorem.lean) |
| Condition (3.7b), higher moments | [`gaussian_eq37b`](TTsDGMRES/BTTSHigh.lean) |
| Theorem 3.1, simultaneous norm bounds | [`tensor_embedding`](TTsDGMRES/BTTSTensor.lean) |
| Equation (3.5) and Theorem 3.1, operator norm | [`eq35` and `tensor_operator`](TTsDGMRES/BTTSOperator.lean) |

The code stores the orthonormal basis as rows of the transposed basis matrix. The subspace is fixed before drawing the sketch. The proof uses exact arithmetic. The [root module](TTsDGMRES.lean) also imports proofs concerning residual bounds, truncation and the Drazin-inverse solution. The audit covers the listed mathematical declarations. Floating-point execution and the experimental results are outside its scope.

The proof code is distributed under the repository's [MIT license](../../LICENSE).
