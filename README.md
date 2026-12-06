# The Cost of Trust — Research Reproducibility Artifact

Companion code and archived synthetic results for *The Cost of Trust: Timing Privacy and Distributed Deadline-Constrained Scheduling for Blockchain-Enabled Agentic AI* (enterprise-reliability revision, December 2026). The paper is unpublished. This repository is a research artifact, not a production blockchain implementation.

## Contents

- 13 Python scripts: single-publisher and distributed simulations, statistical analysis, cryptographic checks, benchmarks, and figure/table generation.
- 18 archived CSV datasets: 1,320 single-publisher runs, 864 distributed simulations, 288 capacity sensitivity evaluations, and 15 measured single-host trials, plus derived analyses.
- Generated figures and LaTeX tables, an illustrative Solidity registry, dependency pins, recorded environment, MIT license and citation metadata inherited from the source archive.

All original scripts and CSVs are byte-for-byte unchanged. Files remain in the repository root because the programs locate inputs and write outputs alongside their own source files. The manuscript, supplement, and submission correspondence are intentionally excluded. `ARCHIVED_SHA256SUMS.txt` records the original script and CSV hashes; regenerated outputs may differ.

## Quick start

Use Python 3.13.5 in a Linux environment (the recorded benchmark used a four-core CPU quota). The local benchmark reads Linux `/proc/cpuinfo` and cgroup v2 `/sys/fs/cgroup/cpu.max`; it is not portable to native macOS or Windows unchanged. WSL2 or a suitable Linux container may be used if these files are available.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test_experiment.py
python test_distributed.py
```

## Reproduce experiments

Run in a separate working copy or branch: the scripts overwrite archived results in place. Save the original snapshot before running. The full sweep may be computationally expensive. Hardware-dependent timings need not reproduce exactly.

```bash
# Single-publisher study
python experiment.py
python uncertainty.py
python mi_diagnostics.py
python evidence.py
python test_experiment.py
python make_figures.py
python make_supp_tables.py
python uncertainty_tables.py

# Distributed study and local benchmark
python distributed.py
python test_distributed.py
python distributed_intervals.py
python local_workers.py
python make_distributed_figures.py
```

## Scope and limitations

All simulated workloads are synthetic, not real user traces. Publisher lanes and ledger service are simulated; no deployed blockchain consensus, multi-machine network, or human-subject study is claimed. The local benchmark measures actual multiprocessing and a serialized SQLite sink, not blockchain throughput. `AnchorRegistry.sol` is illustrative, not compiled, audited or deployed. Fixture keys and openings are not production credentials. DPADS and FeedbackPack comparisons are exploratory; FeedbackPack was developed after initial results and tested on the same grid. The full experimental sweep was not rerun during this repository packaging.

## Citation and license

See `CITATION.cff` and `LICENSE` (inherited from the enterprise-reliability archive). Verify author metadata, publication status and permission to release before making this repository public. Add a repository URL or archival DOI only after it exists.
