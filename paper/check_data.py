"""Check the data files of the paper (paper/data/*.h5).  From the repository root:

    python3 paper/check_data.py [--replay K] [--resimulate K] [files ...]

For every study file:
  1. format: format/version attributes, configuration, stored systems;
  2. completeness: every calculation listed in the configuration is present;
  3. consistency of every run: sampled indices sorted, distinct, inside [0, N); number of
     samples; measured values on the binomial grid of the Hadamard test (2k/M - 1, k
     integer) for the stored number of shots M; T_max and runtime recomputed from the
     indices; errors recomputed from the stored estimates and target energies; per-stage
     sample counts;
  4. --resimulate K: for K random runs per file the samples and the shot noise are
     generated again from the stored spectrum and the seed, and compared with the stored ones;
  5. --replay K: for K random runs per file the recovery (IVDST, MUSIC, least squares) is
     repeated from the stored samples only, and the estimates are compared with the stored
     ones (tolerance 1e-7 Ha).
Exit status 1 if any check fails.
"""
import os, sys, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from types import SimpleNamespace
from cqpe.datastore import Study, FORMAT_VERSION
from cqpe.music import match_errors
from cqpe.pipeline import (summarize, n_samples_paper, sample_indices, measure,
                           recover_and_estimate)
from cqpe.multistage import stage_plan, acquire_multistage, recover_multistage

DATA = os.path.join(HERE, "data")
TOL_EST = 1e-7
PROBLEMS = []


def bad(fn, msg):
    PROBLEMS.append(f"{fn}: {msg}")
    print(f"  FAIL {msg}")


def expected_runs(st):
    c = st.config
    s = st.meta["study"]
    if "repeats" in c:                                     # scans
        s0 = c.get("seed0", 0)
        return {f"N{N:05d}_seed{sd:02d}" for N in c["N"] for sd in range(s0, s0 + c["repeats"])}
    if s == "fig2_convergence":
        return {"multistage_run", "cold", "warm"}
    if s == "fig5_music":
        return {f"N{N:05d}_seed{c['seed']:02d}" for N in c["N"]}
    if s == "fig7_initial_state":
        return {f"ndet{nd:04d}_N{N:05d}_seed{sd:02d}" for nd in c["ndet"] for N in c["N"] for sd in c["seeds"]}
    if s == "si_fft_music":
        return {f"N{N:05d}_seed{sd:02d}" for N in c["N"] for sd in c["seeds"]}
    return set(st.run_ids)


def system_name(st, r):
    return r.get("system") if r.get("system") in st.systems else st.systems[0]


def check_run(fn, st, r):
    if "idx" not in r and "N" not in r:
        return 0
    a = st.arrays(r["run_id"])
    if "idx" not in a:
        return 0
    idx, z, N = a["idx"], a["z"], int(r["N"])
    sy = st.system(system_name(st, r))
    dt, ref = sy["dt"], sy["target_energies"]
    n = 0
    if not (np.all(np.diff(idx) > 0) and idx.min() >= 0 and idx.max() < N):
        bad(fn, f"{r['run_id']}: sampled indices not sorted/distinct/inside [0, N)")
    if idx.size != r["m"] or z.size != idx.size:
        bad(fn, f"{r['run_id']}: number of samples {idx.size} != m = {r['m']}")
    M = int(r["shots"])
    for part in (z.real, z.imag):
        k = (part + 1) * M / 2
        if np.max(np.abs(k - np.round(k))) > 1e-9:
            bad(fn, f"{r['run_id']}: measured values not on the Hadamard-test grid for M = {M}")
            break
    if abs(r["t_max"] - idx.max() * dt) > 1e-9 * max(1, r["t_max"]):
        bad(fn, f"{r['run_id']}: t_max inconsistent")
    if abs(r["runtime"] - M * np.sum(idx * dt)) > 1e-9 * r["runtime"]:
        bad(fn, f"{r['run_id']}: runtime inconsistent")
    if "stage_m" in a and int(np.sum(a["stage_m"])) != idx.size:
        bad(fn, f"{r['run_id']}: per-stage sample counts do not add up")
    if a.get("x_rec") is not None and a["x_rec"].size != N:
        bad(fn, f"{r['run_id']}: recovered signal has length {a['x_rec'].size} != N")
    for est in ("music", "nls", "nlsc"):
        if f"{est}_est" in a and f"{est}_err" in a:
            sm = summarize(a[f"{est}_est"], ref)
            if np.max(np.abs(sm["err"] - a[f"{est}_err"])) > 1e-12 or \
                    abs(sm["avg_err_ee"] - r[f"{est}_avg_err_ee"]) > 1e-12 or \
                    abs(sm["max_err"] - r[f"{est}_max_err"]) > 1e-12:
                bad(fn, f"{r['run_id']}: stored {est} errors differ from the recomputed ones")
            n += 1
    if "fft_est" in a and np.max(np.abs(match_errors(a["fft_est"], ref) - a["fft_err"])) > 1e-12:
        bad(fn, f"{r['run_id']}: FFT errors inconsistent")
    return n


def _plan(st, r):
    """(multistage?, stage Ns, requested samples per stage, s) of a stored run."""
    c = st.config
    multi = c.get("multistage") if "repeats" in c else st.config.get("multistage")
    if "repeats" in c and not c.get("multistage"):
        multi = None
    s = int(r.get("s_music", 4))
    if multi:
        Ns, ms = stage_plan(int(r["N"]), int(r["m"]), multi["n_stages"], multi["growth"], multi["alloc"])
        if multi["alloc"] == "paper":
            ms = [n_samples_paper(s, Nk) for Nk in Ns]
        return multi, Ns, ms, s
    return None, [int(r["N"])], [int(r["samples_requested"])], s


def resimulate(fn, st, r):
    sy = st.system(system_name(st, r))
    spec = SimpleNamespace(energies=sy["energies"], weights=sy["weights"])
    multi, Ns, ms, s = _plan(st, r)
    rng = np.random.default_rng(int(r["seed"]))
    a = st.arrays(r["run_id"])
    if multi:
        idx, z = acquire_multistage(spec, sy["dt"], Ns, ms, int(r["shots"]), rng)
    else:
        idx = sample_indices(st.config.get("sampling", "uniform"), Ns[0], ms[0], rng)
        z, _ = measure(spec, sy["dt"], idx, int(r["shots"]), rng)
    same = idx.size == a["idx"].size and np.all(idx == a["idx"]) and np.max(np.abs(z - a["z"])) < 1e-12
    print(f"  resimulate {r['run_id']}: samples and shot noise {'identical' if same else 'DIFFERENT'}")
    if not same:
        bad(fn, f"{r['run_id']}: re-simulated samples differ from the stored ones")


def replay(fn, st, r):
    sy = st.system(system_name(st, r))
    a = st.arrays(r["run_id"])
    multi, Ns, ms, s = _plan(st, r)
    ivkw = dict(st.config.get("ivdst", {}))
    shots = int(r["shots"])
    if multi:
        out, _, _ = recover_multistage(a["idx"], a["z"], list(a["stage_N"]), sy["dt"], s, shots, ivkw,
                                       True, multi.get("stage_max_iter"))
    else:
        out = recover_and_estimate(a["z"], a["idx"], int(r["N"]), sy["dt"], s, ivkw, True, shots)
    d = max(np.max(np.abs(out["est_music"] - a["music_est"])), np.max(np.abs(out["est_nls"] - a["nls_est"])))
    print(f"  replay {r['run_id']}: max |estimate difference| = {d:.1e} Ha")
    if d > TOL_EST:
        bad(fn, f"{r['run_id']}: replayed estimates differ by {d:.1e} Ha")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--replay", type=int, default=0)
    ap.add_argument("--resimulate", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = a.files or sorted(os.path.join(DATA, f) for f in os.listdir(DATA) if f.endswith(".h5"))
    pick = np.random.default_rng(a.seed)
    for fn in files:
        name = os.path.basename(fn)
        st = Study(fn)
        print(f"{name}: study {st.meta['study']}, {len(st)} runs, code {st.meta['code_hash']}, "
              f"created {st.meta['created']}")
        if int(st.meta["format_version"]) != FORMAT_VERSION:
            bad(name, f"format version {st.meta['format_version']}")
        missing = expected_runs(st) - set(st.run_ids)
        if missing:
            bad(name, f"{len(missing)} calculations missing, e.g. {sorted(missing)[:3]}")
        for sysn in st.systems:
            sy = st.system(sysn)
            if abs(np.sum(sy["weights"]) - 1) > 1e-8:
                bad(name, f"system {sysn}: weights do not sum to 1")
        nest = sum(check_run(name, st, r) for r in st.rows)
        print(f"  consistency checks on {len(st)} runs ({nest} estimate sets) done")
        runs = [r for r in st.rows if "seed" in r and "m" in r and r["run_id"] not in ("cold", "warm")]
        if runs:
            for k in pick.choice(len(runs), size=min(a.resimulate, len(runs)), replace=False):
                resimulate(name, st, runs[k])
            for k in pick.choice(len(runs), size=min(a.replay, len(runs)), replace=False):
                replay(name, st, runs[k])
    print()
    if PROBLEMS:
        print(f"{len(PROBLEMS)} problem(s):")
        print("\n".join(PROBLEMS))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
