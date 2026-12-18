"""Exact spectra and approximate initial states for small molecules (PySCF only).

The autocorrelation z(t) = <psi0| e^{-iHt} |psi0> only depends on the eigenvalues
E_i of H in the particle/spin sector of psi0 and on the weights |<E_i|psi0>|^2.
Everything is therefore done in PySCF's determinant (alpha-string x beta-string)
basis: no qubit mapping is needed (Jordan-Wigner does not change spectrum or overlaps).
"""
from dataclasses import dataclass, field
import numpy as np
from pyscf import gto, scf, fci, ci


@dataclass
class SpectralData:
    energies: np.ndarray            # all eigenvalues in the sector (Ha, total energy incl. E_nuc)
    weights: np.ndarray             # |<E_i|psi0>|^2, sums to 1
    s2: np.ndarray                  # <S^2> of every eigenvector
    target_idx: np.ndarray          # indices (into energies) of targeted eigenstates
    target_energies: np.ndarray
    target_overlaps: np.ndarray     # |<E_target|psi0>|^2
    singlet_idx: np.ndarray         # indices of singlet eigenstates (ascending energy)
    info: dict = field(default_factory=dict)


def h4_geometry(a, b=None):
    """Rectangular H4 in the xy plane with sides a, b (Angstrom). b=None -> square."""
    b = a if b is None else b
    return [("H", (0.0, 0.0, 0.0)), ("H", (a, 0.0, 0.0)),
            ("H", (a, b, 0.0)), ("H", (0.0, b, 0.0))]


def build_mol(atoms, basis="sto-3g"):
    return gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)


def _full_fci_matrix(h1, eri, norb, nelec):
    """Dense FCI Hamiltonian in the (alpha,beta) determinant basis (electronic part)."""
    na = fci.cistring.num_strings(norb, nelec[0])
    nb = fci.cistring.num_strings(norb, nelec[1])
    dim = na * nb
    h2e = fci.direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5)
    H = np.empty((dim, dim))
    e = np.zeros(dim)
    for k in range(dim):
        e[:] = 0.0
        e[k] = 1.0
        H[:, k] = fci.direct_spin1.contract_2e(h2e, e.reshape(na, nb), norb, nelec).ravel()
    return 0.5 * (H + H.T)


def _canonicalize(evals, evecs, tol=1e-8):
    """Make eigenvectors reproducible across machines/BLAS builds. Inside every degenerate
    block the basis is fixed by diagonalising a generic diagonal operator D = diag(0,1,...)/n
    restricted to the block (an orthonormal rotation, so the block span is untouched); then
    every vector gets its largest-magnitude component positive. The input state is a sum of
    truncated eigenvector approximations, so these conventions change its overlaps."""
    V = evecs.copy()
    n = len(evals)
    d = np.arange(V.shape[0], dtype=float) / V.shape[0]
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(evals[j] - evals[i]) < tol:
            j += 1
        if j - i > 1:
            B = V[:, i:j]
            _, R = np.linalg.eigh(B.T @ (d[:, None] * B))
            V[:, i:j] = B @ R
        i = j
    piv = np.argmax(np.round(np.abs(V), 10) - 1e-12 * np.arange(V.shape[0])[:, None], axis=0)
    signs = np.sign(V[piv, np.arange(V.shape[1])])
    signs[signs == 0] = 1.0
    return V * signs


def _canonical_sign(v):
    k = int(np.argmax(np.round(np.abs(v), 10) - 1e-12 * np.arange(v.size)))
    return v if v[k] >= 0 else -v


def molecular_spectrum(atoms, basis="sto-3g", target_singlets=(0, 1, 2, 3),
                       state_method="cisd", cisd_tol=0.1, ndet=None, nroots_cisd=8,
                       verbose=False):
    """Exact sector spectrum + weights of an approximate multi-state input |psi0>.

    psi0 = normalize( sum_k phi_k/|phi_k| ), phi_k approximations to the target singlets:
      state_method="cisd": CISD root k, truncated to determinants with |c|>cisd_tol (paper default)
      state_method="fci_tol": exact FCI vector truncated to determinants with |c|>cisd_tol
      state_method="fci_ndet": exact FCI vector truncated to its `ndet` largest determinants
                               (as in the paper's H8 / initial-state study)
    """
    mol = build_mol(atoms, basis)
    mf = scf.RHF(mol).run()
    # canonical MO signs (largest AO coefficient positive, ties -> lowest AO index): the
    # determinant basis, hence "the n largest determinants", must not depend on the run
    C = mf.mo_coeff
    piv = np.argmax(np.round(np.abs(C), 8) - 1e-12 * np.arange(C.shape[0])[:, None], axis=0)
    mf.mo_coeff = C * np.where(C[piv, np.arange(C.shape[1])] < 0, -1.0, 1.0)
    norb = mf.mo_coeff.shape[1]
    nelec = (mol.nelectron // 2, mol.nelectron // 2)
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    from pyscf import ao2mo
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
    H = _full_fci_matrix(h1, eri, norb, nelec)
    evals, evecs = np.linalg.eigh(H)
    evecs = _canonicalize(evals, evecs)
    evals = evals + mol.energy_nuc()
    na = fci.cistring.num_strings(norb, nelec[0])
    nb = fci.cistring.num_strings(norb, nelec[1])
    s2 = np.array([fci.spin_op.spin_square0(evecs[:, k].reshape(na, nb), norb, nelec)[0]
                   for k in range(evecs.shape[1])])
    singlet_idx = np.where(np.abs(s2) < 1e-4)[0]
    target_idx = singlet_idx[list(target_singlets)]

    approx = []
    if state_method == "cisd":
        myci = ci.CISD(mf)
        myci.nroots = max(nroots_cisd, max(target_singlets) + 1)
        myci.verbose = 0
        ecisd, civecs = myci.kernel()
        civecs = civecs if isinstance(civecs, list) else [civecs]
        fcivecs = [_canonical_sign(ci.cisd.to_fcivec(c, norb, nelec).ravel()) for c in civecs]
        # map CISD roots to target singlets by maximal overlap with exact targets
        for ti in target_idx:
            ov = [abs(evecs[:, ti] @ f) for f in fcivecs]
            v = fcivecs[int(np.argmax(ov))].copy()
            v[np.abs(v) < cisd_tol] = 0.0
            approx.append(v / np.linalg.norm(v))
    elif state_method == "fci_tol":
        # exact FCI vector truncated to determinants with |c| > tol (paper: "|c|>0.1")
        for ti in target_idx:
            v = evecs[:, ti].copy()
            v[np.abs(v) < cisd_tol] = 0.0
            approx.append(v / np.linalg.norm(v))
    elif state_method == "fci_ndet":
        for ti in target_idx:
            v = evecs[:, ti].copy()
            # deterministic order: |c| rounded to 1e-10 (symmetric molecules have exactly tied
            # coefficients), ties broken by determinant index
            keep = np.argsort(-np.round(np.abs(v), 10), kind="stable")[:ndet]
            w = np.zeros_like(v)
            w[keep] = v[keep]
            approx.append(w / np.linalg.norm(w))
    elif state_method == "exact":
        approx = [evecs[:, ti] for ti in target_idx]
    else:
        raise ValueError(state_method)

    psi0 = np.sum(approx, axis=0)
    psi0 /= np.linalg.norm(psi0)
    amps = evecs.T @ psi0
    weights = amps ** 2
    weights /= weights.sum()
    # individual-state fidelities |<approx_k|exact_k>|^2
    fid = np.array([(evecs[:, ti] @ a) ** 2 for ti, a in zip(target_idx, approx)])
    # HF weight in exact GS and natural occupation numbers (correlation diagnostics)
    gs = evecs[:, singlet_idx[0]].reshape(na, nb)
    dm1 = fci.direct_spin1.make_rdm1(gs, norb, nelec)
    nocc = np.sort(np.linalg.eigvalsh(dm1))[::-1]
    info = dict(norb=norb, nelec=nelec, dim=H.shape[0], e_hf=mf.e_tot,
                hf_weight_gs=float(gs[0, 0] ** 2), natural_occupations=nocc,
                state_fidelities=fid,
                ndet_per_state=[int(np.count_nonzero(a)) for a in approx])
    if verbose:
        print(f"E_HF={mf.e_tot:.6f}  dim={H.shape[0]}  |c_HF|^2(GS)={info['hf_weight_gs']:.4f}")
        print("target energies", evals[target_idx], "overlaps", weights[target_idx], "fid", fid)
    return SpectralData(energies=evals, weights=weights, s2=s2, target_idx=target_idx,
                        target_energies=evals[target_idx], target_overlaps=weights[target_idx],
                        singlet_idx=singlet_idx, info=info)


def cisd_target_energies(atoms, basis="sto-3g", target_singlets=(0,), nroots_cisd=8):
    """CISD total energies of the roots assigned to the target singlets.

    Same CISD calculation and root assignment as state_method="cisd" in molecular_spectrum:
    RHF reference, `nroots_cisd` CISD roots, each target singlet assigned to the root with the
    largest overlap with the exact eigenvector (the exact eigenvectors are used only for this
    assignment). Returns (energies, root indices, overlaps of the assigned roots)."""
    mol = build_mol(atoms, basis)
    mf = scf.RHF(mol).run(verbose=0)
    norb = mf.mo_coeff.shape[1]
    nelec = (mol.nelectron // 2, mol.nelectron // 2)
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    from pyscf import ao2mo
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
    evals, evecs = np.linalg.eigh(_full_fci_matrix(h1, eri, norb, nelec))
    na = fci.cistring.num_strings(norb, nelec[0])
    nb = fci.cistring.num_strings(norb, nelec[1])
    s2 = np.array([fci.spin_op.spin_square0(evecs[:, k].reshape(na, nb), norb, nelec)[0]
                   for k in range(evecs.shape[1])])
    target_idx = np.where(np.abs(s2) < 1e-4)[0][list(target_singlets)]
    myci = ci.CISD(mf)
    myci.nroots = max(nroots_cisd, max(target_singlets) + 1)
    myci.verbose = 0
    myci.kernel()
    civecs = myci.ci if isinstance(myci.ci, list) else [myci.ci]
    fcivecs = [ci.cisd.to_fcivec(c, norb, nelec).ravel() for c in civecs]
    e_tot = np.atleast_1d(myci.e_tot)
    roots, ovs = [], []
    for ti in target_idx:
        ov = np.array([abs(evecs[:, ti] @ f) / np.linalg.norm(f) for f in fcivecs])
        roots.append(int(np.argmax(ov))); ovs.append(float(ov.max()))
    return e_tot[roots], np.array(roots), np.array(ovs)
