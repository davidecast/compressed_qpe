"""Test systems.

H4 (6-31G) systems were used for the first rerun; LiH and H8 (STO-3G) are the systems of the
paper (arXiv:2507.12438): same geometries, targets and input-state recipes as there.
Each system has its own time step dt (a.u. per grid point) chosen so that every populated
eigenvalue satisfies |E dt| < pi (no aliasing) without an energy shift.
"""
import os
import pickle
from .molecule import molecular_spectrum, h4_geometry

DT = 0.5   # default (H4)

SYSTEMS = {
    # ---- first rerun (H4, 6-31G) --------------------------------------------------------
    "h4_weak": dict(geom=(1.0, 1.5), basis="6-31g", state_method="fci_tol", cisd_tol=0.1, dt=0.5),
    "h4_strong": dict(geom=(2.0, 2.0), basis="6-31g", state_method="fci_tol", cisd_tol=0.1, dt=0.5),
    # ---- paper systems -------------------------------------------------------------------
    # LiH at 1.66 A, STO-3G; GS, S1, S4, S5; input = CISD roots cut to |c| > 0.1 (paper).
    # Populated spectrum -7.88 ... -1.31 Ha -> |E dt| <= 1.97 with dt = 0.25 a.u.
    "lih": dict(atoms=[("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.66))], basis="sto-3g",
                target_singlets=(0, 1, 4, 5), state_method="cisd", cisd_tol=0.1, dt=0.25),
    # H8 chain, r_HH = 2 A, STO-3G; GS, S2, S4, S6; input = 120 largest FCI determinants per
    # state (paper; total target overlap 0.554). Populated spectrum -3.80 ... +0.41 Ha.
    "h8": dict(atoms=[("H", (0.0, 0.0, 2.0 * i)) for i in range(8)], basis="sto-3g",
               target_singlets=(0, 2, 4, 6), state_method="fci_ndet", ndet=120, dt=0.5),
    # H8, single target S4 for the initial-state study (ndet is overridden per run)
    "h8_s4": dict(atoms=[("H", (0.0, 0.0, 2.0 * i)) for i in range(8)], basis="sto-3g",
                  target_singlets=(4,), state_method="fci_ndet", ndet=120, dt=0.5),
}

_CACHE = os.path.join(os.path.dirname(__file__), "..", "results", "spectra")


def get_dt(name):
    return SYSTEMS[name.split(":")[0]].get("dt", DT)


def system_definition(name, **overrides):
    """Everything that defines a system (geometry, basis, targets, input-state recipe, dt),
    as stored in the data files."""
    cfg = dict(SYSTEMS[name.split(":")[0]])
    cfg.update(overrides)
    if "geom" in cfg:
        cfg["atoms"] = h4_geometry(*cfg.pop("geom"))
    cfg["dt"] = get_dt(name)
    cfg["name"] = name
    cfg["units"] = dict(geometry="Angstrom", energy="Hartree", time="atomic units")
    return cfg


def get_system(name, **overrides):
    cfg = dict(SYSTEMS[name.split(":")[0]])
    cfg.update(overrides)
    cfg.pop("dt", None)
    key = name + "_" + "_".join(f"{k}={v}" for k, v in sorted(overrides.items()))
    os.makedirs(_CACHE, exist_ok=True)
    fn = os.path.join(_CACHE, key.replace("/", "_") + ".pkl")
    if os.path.exists(fn):
        with open(fn, "rb") as fh:
            return pickle.load(fh)
    if "geom" in cfg:
        a, b = cfg.pop("geom")
        atoms = h4_geometry(a, b)
    else:
        atoms = cfg.pop("atoms")
    spec = molecular_spectrum(atoms, cfg.pop("basis"), **cfg)
    with open(fn, "wb") as fh:
        pickle.dump(spec, fh)
    return spec
