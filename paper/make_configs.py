"""Write the JSON configurations of every scan used in the paper (arXiv:2507.12438, revised).

Scans (all with M = 100 shots per sample for Re and for Im, s log s log N uniformly drawn
samples, IVDST defaults of cqpe.ivdst, MUSIC with s = 4 and the least-squares refinement;
every run stores the MUSIC, real-amplitude and complex-amplitude estimates on the same data):

  lih_single, lih_multistage   LiH (weak correlation): Fig. 3, Fig. 6a, SI figures
  h8_single,  h8_multistage    H8 chain (strong correlation): Fig. 4, Fig. 6b, SI figures
  lih_shots_M<M>               LiH, N fixed, M = 30 ... 3000 shots per sample: SI (refinement)
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
CFG, RES = os.path.join(HERE, "configs"), os.path.join(HERE, "data")
os.makedirs(CFG, exist_ok=True); os.makedirs(RES, exist_ok=True)

IVDST = {"tau": 1e-3, "step": 0.5, "max_iter": 600, "tol": 1e-6, "rank_cap": 20,
         "backend": "auto", "variant": "paper", "t_mode": "trace", "balanced_init": True}
MULTI = {"n_stages": 3, "growth": 2.0, "alloc": "paper", "stage_max_iter": 200}
REPEATS = 10

# signal lengths: geometric grid (factor sqrt 2); T_max ~ N dt with dt = 0.25 a.u. (LiH),
# 0.5 a.u. (H8). The shortest signals (LiH N < 181, H8 N < 724) do not resolve all four
# eigenvalues; they are included to extend the range of T_max.
N_LIH = [45, 64, 90, 128, 181, 256, 362, 512, 724, 1024, 1448, 2048, 2896, 4096]
N_H8 = [64, 90, 128, 181, 256, 362, 512, 724, 1024, 1448, 2048, 2896, 4096, 5793, 8192]
DESC = {
    "single": "all s log s log N samples drawn at once over [0, T_max], Alg. 3 initialization",
    "multistage": "3 stages N/4, N/2, N; s log s log N_k new samples per stage in the new window; "
                  "warm start (Alg. 2) from the previous stage",
}

cfgs = []
for sysn, Ns in (("lih", N_LIH), ("h8", N_H8)):
    cfgs.append(dict(tag=f"{sysn}_single", system=sysn, N=Ns, repeats=REPEATS,
                     shots="const:50", samples="paper", sampling="uniform", ivdst=IVDST,
                     description=f"{sysn}: scaling scan, single stage ({DESC['single']})"))
    cfgs.append(dict(tag=f"{sysn}_multistage", system=sysn, N=Ns, repeats=REPEATS,
                     shots="const:50", samples="paper", multistage=MULTI, ivdst=IVDST,
                     description=f"{sysn}: scaling scan, multistage ({DESC['multistage']})"))
for M in (30, 100, 300, 1000, 3000):
    cfgs.append(dict(tag=f"lih_shots_M{M}", system="lih", N=[1024], repeats=REPEATS,
                     shots=f"const:{M}", samples="paper", sampling="uniform", ivdst=IVDST,
                     description=f"lih: fixed N = 1024, {M} shots per sample, single stage"))

names = []
for c in cfgs:
    c["out"] = f"paper/data/{c['tag']}.h5"              # relative to the repository root
    fn = os.path.join(CFG, f"{c['tag']}.json")
    json.dump(c, open(fn, "w"), indent=1)
    names.append(f"paper/configs/{c['tag']}.json")
open(os.path.join(CFG, "queue.txt"), "w").write("\n".join(names) + "\n")
print("\n".join(names))
