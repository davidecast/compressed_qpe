"""Storage of every calculation in one documented format (HDF5, one file per study).

Layout of a study file (format "cqpe-study", version 1)::

    /                         attrs: format, format_version, study, description, created,
                                     command, code_hash, versions (JSON), config (JSON)
    /systems/<name>/          one group per molecular system / input state used
        energies, weights, s2, target_idx, target_energies, target_overlaps, singlet_idx
                              attrs: dt, definition (JSON: atoms, basis, input-state recipe)
    /runs/<run_id>/           one group per calculation
        attrs                 scalar results and parameters (N, seed, system, t_max, runtime,
                              errors, timings, ...), written as they come
        datasets              arrays: sampled indices `idx`, measured samples `z` (complex),
                              recovered signal `x_rec`, estimates `*_est`, errors `*_err`,
                              stage plan `stage_N`, `stage_m`, curves of the experiment, ...

All energies in Hartree, times in atomic units; sample n is taken at t_n = n * dt.
Measured samples are the Hadamard-test estimates of z(t_n) with `shots` shots for Re z and
`shots` for Im z. Runs are appended as soon as they finish, so an interrupted study can be
resumed; `load_study` reads everything back without any recomputation.
"""
import datetime, hashlib, json, os, platform, sys
import numpy as np
import h5py

FORMAT = "cqpe-study"
FORMAT_VERSION = 1
_BIG = 64          # arrays longer than this are not loaded with the run table (lazy access)


# ----------------------------------------------------------------------------- metadata
CODE_FILES = ("cqpe/*.py", "scripts/scan.py", "paper/make_configs.py", "paper/experiments.py")


def code_hash(root=None):
    """sha256 (first 12 hex digits) of the code that produces the data: the cqpe package,
    scripts/scan.py, paper/make_configs.py and paper/experiments.py (not the figure and
    check scripts, which only read the data)."""
    import glob
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    for pat in CODE_FILES:
        for fn in sorted(glob.glob(os.path.join(root, pat))):
            with open(fn, "rb") as fh:
                h.update(os.path.relpath(fn, root).encode() + fh.read())
    return h.hexdigest()[:12]


def versions():
    import scipy
    out = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               h5py=h5py.__version__, platform=platform.platform(), cpus=os.cpu_count())
    try:
        import pyscf
        out["pyscf"] = pyscf.__version__
    except ImportError:
        pass
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


# ----------------------------------------------------------------------------- writing
def create_study(path, study, description, config, command=None, exist_ok=True):
    """Create the file (or reopen an existing one with the same study name and config)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cfg = json.dumps(_jsonable(config), sort_keys=True)
    if os.path.exists(path) and exist_ok:
        with h5py.File(path, "r") as f:
            if f.attrs.get("study") != study:
                raise ValueError(f"{path} contains study {f.attrs.get('study')}, not {study}")
            if f.attrs.get("config") != cfg:
                raise ValueError(f"{path}: configuration changed; delete the file to redo the study")
        return path
    with h5py.File(path, "w") as f:
        f.attrs.update(format=FORMAT, format_version=FORMAT_VERSION, study=study,
                       description=description, config=cfg,
                       created=datetime.datetime.now().isoformat(timespec="seconds"),
                       command=command or " ".join(sys.argv), code_hash=code_hash(),
                       versions=json.dumps(versions()))
        f.create_group("systems")
        f.create_group("runs")
    return path


def add_system(path, name, spec, dt, definition):
    """Store the spectrum and the input-state weights of a system (once per name)."""
    with h5py.File(path, "a") as f:
        if name in f["systems"]:
            return
        g = f["systems"].create_group(name)
        for k in ("energies", "weights", "s2", "target_idx", "target_energies",
                  "target_overlaps", "singlet_idx"):
            g.create_dataset(k, data=np.asarray(getattr(spec, k)))
        g.attrs["dt"] = float(dt)
        g.attrs["definition"] = json.dumps(_jsonable(definition), sort_keys=True)
        g.attrs["info"] = json.dumps(_jsonable({k: v for k, v in spec.info.items()
                                                if np.isscalar(v) or isinstance(v, (list, tuple))}))


def done_runs(path):
    if not os.path.exists(path):
        return set()
    with h5py.File(path, "r") as f:
        return set(f["runs"].keys())


def add_run(path, run_id, scalars, arrays=None):
    """Append one calculation. scalars: str/int/float/bool; arrays: numpy arrays."""
    with h5py.File(path, "a") as f:
        if run_id in f["runs"]:
            del f["runs"][run_id]
        g = f["runs"].create_group(run_id)
        for k, v in scalars.items():
            if v is None:
                continue
            if isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            g.attrs[k] = v
        for k, v in (arrays or {}).items():
            if v is None:
                continue
            v = np.asarray(v)
            big = v.size > _BIG
            g.create_dataset(k, data=v, compression="gzip" if big else None,
                             compression_opts=4 if big else None)
        f.flush()


def split_row(row):
    """Split a result dict into scalars and arrays."""
    scal, arr = {}, {}
    for k, v in row.items():
        if isinstance(v, (list, tuple, np.ndarray)):
            arr[k] = np.asarray(v)
        elif isinstance(v, (dict,)):
            scal[k] = json.dumps(_jsonable(v))
        else:
            scal[k] = v
    return scal, arr


# ----------------------------------------------------------------------------- reading
class Study:
    """Read-only access to a study file.

    st = Study("paper/data/lih_multistage.h5")
    st.rows        -> list of dicts (scalars + short arrays) in run-id order
    st.table()     -> pandas.DataFrame of the scalar columns (requires pandas)
    st.array(run_id, "z")  -> any stored array
    st.system(name)        -> dict with the stored spectrum of a system
    st.config, st.meta
    """

    def __init__(self, path):
        self.path = path
        with h5py.File(path, "r") as f:
            if f.attrs.get("format") != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file")
            self.meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
            self.config = json.loads(self.meta["config"])
            self.meta["versions"] = json.loads(self.meta["versions"])
            self.systems = sorted(f["systems"].keys())
            self.run_ids = sorted(f["runs"].keys())
            self.rows = []
            for rid in self.run_ids:
                g = f["runs"][rid]
                row = {"run_id": rid}
                for k, v in g.attrs.items():
                    row[k] = v.item() if isinstance(v, np.generic) else v
                for k, d in g.items():
                    if d.size <= _BIG:
                        row[k] = d[()]
                self.rows.append(row)

    def array(self, run_id, name):
        with h5py.File(self.path, "r") as f:
            return f["runs"][run_id][name][()]

    def arrays(self, run_id):
        with h5py.File(self.path, "r") as f:
            return {k: d[()] for k, d in f["runs"][run_id].items()}

    def system(self, name):
        with h5py.File(self.path, "r") as f:
            g = f["systems"][name]
            out = {k: d[()] for k, d in g.items()}
            out["dt"] = float(g.attrs["dt"])
            out["definition"] = json.loads(g.attrs["definition"])
            return out

    def table(self):
        import pandas as pd
        return pd.DataFrame(flat_rows(self.rows))

    def __len__(self):
        return len(self.rows)


def flat_rows(rows):
    """Scalars, plus short arrays flattened into name_0, name_1, ... (for CSV export)."""
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                if v.ndim == 0:
                    d[k] = v.item()
                elif v.ndim == 1 and v.size <= 16:
                    for i, x in enumerate(v):
                        d[f"{k}_{i}"] = x.item() if hasattr(x, "item") else x
            else:
                d[k] = v
        out.append(d)
    return out


def export_csv(path_h5, path_csv=None):
    """One line per run with every scalar column (complex values as real/imag parts)."""
    import csv
    st = Study(path_h5)
    rows = flat_rows(st.rows)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    path_csv = path_csv or os.path.splitext(path_h5)[0] + "_runs.csv"
    with open(path_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(k, "")) for k in cols])
    return path_csv


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, complex):
        return f"{v.real!r}{v.imag:+.17g}j"
    return v
