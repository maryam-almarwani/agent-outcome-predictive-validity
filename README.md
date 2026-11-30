# Information Availability and Predictive Validity in Autonomous Software Engineering Agents

Research artifact for the cross-benchmark empirical study of SWE-bench Verified and SWE-bench Pro V1. The primary cohorts comprise 2,447 and 5,580 archived task–agent outcomes, respectively. Failure is the positive class.

## Contents

- `scripts/`: Python exports of the experimental workflows.
- `notebooks/`: notebook entry points for the same Python workflows.
- `inputs/`: frozen archives for local reproduction, named by experimental role.
- `results/`: selected archived aggregate results, separated by experiment.
- `figures/`: archived reliability plots.
- `provenance/`: archived manifests and SHA-256 digests for original and distributed archives.

## Environment

The archived runs report Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6 and pandas 2.2.3. Install dependencies in an isolated environment. Git and network access are required for repository acquisition; the semantic evaluation requires access to the pretrained sentence encoder. Versions of dependencies not recorded in the original manifests are not pinned.

```sh
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
```

## Reproduction

Run commands from the repository root. Each stage writes to a separate `work/` directory and consumes frozen archives from `inputs/`; it does not overwrite archived results.

| Command | Workflow |
|---|---|
| `python run.py 1` | Historical Verified model evaluation from frozen audit input |
| `python run.py 2` | External source discovery (network-dependent; acquisition diagnostics) |
| `python run.py 3` | Pro V1 evaluation and modern Verified eligibility audit using archived discovery inputs |
| `python run.py 4` | Context-matched LR, complete-task sensitivity and cross-cohort contrasts |
| `python run.py 5` | Numerical audit, subgroup metrics, macro-AUC, coverage, calibration and LOAO |
| `python run.py 6` | Joint agent/task exclusion and exact-base-commit structural evaluation |

Stages 4–6 use the original frozen result archives; rerunning earlier stages is not required. Stage 1 disables optional contemporary cohort discovery to reproduce the historical scope. Stage 2 is an acquisition workflow, not evidence of an additional eligible cohort. Network-dependent acquisition can differ from the archived run. The scripts retain the original modeling and bootstrap logic and use local file handling. Notebooks invoke the same runner from the repository root or notebooks directory.

## Interpretation

The oracle configurations use privileged reference-derived attributes for retrospective comparison, not deployable pre-execution prediction. Bootstrap intervals are exploratory, conditional on saved predictions and unadjusted for multiplicity. LOAO permits shared tasks; joint exclusion permits shared repositories. Structural evaluation is restricted to exact available snapshots. Archived benchmark verdicts are not independently re-executed or semantically verified.

## Data and redistribution

Upstream sources include SWE-bench Verified, SWE-bench Pro V1, SWE-bench evaluation archives, and the task-specific source repositories. Source identifiers and revisions are retained in the original archives and manifests. Public availability does not imply unrestricted redistribution. Confirm applicable source licenses and redistribution conditions before publishing input archives or derived records. The supplied `.gitignore` excludes the input ZIPs from normal Git commits. No license is asserted for third-party data or code.

## Validation

The packaged scripts were syntax-checked and input ZIP integrity was checked. The local execution adaptation has not been independently tested end-to-end. Archived result files are retained without numerical modification. Two archived manifests have normalized input filenames; original archive hashes and distributed archive hashes are recorded separately in `provenance/`.
