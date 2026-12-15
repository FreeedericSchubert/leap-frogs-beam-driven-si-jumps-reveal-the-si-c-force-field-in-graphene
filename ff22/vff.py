"""Keating-type valence force field for (Si-doped) graphene, in torch (autograd forces).
E = sum_bonds U_t(r) + sum_angles 1/2 k_th,c (cos th - cos th0,c)^2 + sum_C(CN3) 1/2 k_oop h^2
U_t(r) = D_t (1 - exp(-a_t (r - r0_t)))^2  (Morse; near r0 harmonic with k = 2 D a^2)
h = signed distance of a 3-coordinated C from the plane of its 3 neighbours (pi-bond flatness).
Topology (bonds) is fixed from the starting structure."""
import numpy as np, torch
from ase.neighborlist import neighbor_list
from scipy.optimize import minimize
torch.set_default_dtype(torch.float64)

DEFAULT = dict(  # C-C overwritten by fit_cc, Si by fit_si
    r0_CC=1.4265, D_CC=6.0, a_CC=2.0, kth_C=6.0, cos0_C=-0.5, koop_C=5.0,
    r0_SiC=1.80, D_SiC=4.5, a_SiC=1.6, kth_Si=3.0, cos0_Si=-1/3, koop_Si=0.0)


class Topology:
    def __init__(self, atoms, rc=2.2):
        i, j, S = neighbor_list("ijS", atoms, rc)
        sym = np.array(atoms.get_chemical_symbols()); self.isSi = sym == "Si"
        self.cell = torch.tensor(np.array(atoms.cell))
        keep = i < j
        self.bi, self.bj = torch.tensor(i[keep]), torch.tensor(j[keep]); self.bS = torch.tensor(S[keep], dtype=torch.float64)
        self.btype = torch.tensor((self.isSi[i[keep]] | self.isSi[j[keep]]).astype(int))  # 0 CC, 1 SiC
        nb = [[] for _ in atoms]
        for a, b, s in zip(i, j, S): nb[a].append((b, s))
        A = []; O = []
        for c, lst in enumerate(nb):
            for p in range(len(lst)):
                for q in range(p + 1, len(lst)): A.append((c, lst[p][0], lst[q][0], *lst[p][1], *lst[q][1]))
            if len(lst) == 3: O.append((c, *[x[0] for x in lst], *np.ravel([x[1] for x in lst])))
        A = np.array(A); O = np.array(O).reshape(-1, 13)
        self.ac, self.a1, self.a2 = (torch.tensor(A[:, k]) for k in range(3))
        self.aS1, self.aS2 = torch.tensor(A[:, 3:6], dtype=torch.float64), torch.tensor(A[:, 6:9], dtype=torch.float64)
        self.atype = torch.tensor(self.isSi[A[:, 0]].astype(int))
        self.oc = torch.tensor(O[:, 0]); self.on = torch.tensor(O[:, 1:4]); self.oS = torch.tensor(O[:, 4:].reshape(-1, 3, 3), dtype=torch.float64)
        self.otype = torch.tensor(self.isSi[O[:, 0]].astype(int))


def energy(x, T, p):
    g = lambda k: torch.as_tensor(p[k]) if not torch.is_tensor(p[k]) else p[k]
    st = lambda a, b: torch.stack([g(a), g(b)])
    d = x[T.bj] + T.bS @ T.cell - x[T.bi]; r = d.norm(dim=1)
    D, a, r0 = st("D_CC", "D_SiC")[T.btype], st("a_CC", "a_SiC")[T.btype], st("r0_CC", "r0_SiC")[T.btype]
    E = (D * (1 - torch.exp(-a * (r - r0))) ** 2).sum()
    v1 = x[T.a1] + T.aS1 @ T.cell - x[T.ac]; v2 = x[T.a2] + T.aS2 @ T.cell - x[T.ac]
    cos = (v1 * v2).sum(1) / (v1.norm(dim=1) * v2.norm(dim=1))
    E = E + (0.5 * st("kth_C", "kth_Si")[T.atype] * (cos - st("cos0_C", "cos0_Si")[T.atype]) ** 2).sum()
    if len(T.oc):
        v = x[T.on] + torch.einsum("nki,ij->nkj", T.oS, T.cell) - x[T.oc][:, None, :]
        n = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1); h = (v[:, 0] * n).sum(1) / n.norm(dim=1)
        E = E + (0.5 * st("koop_C", "koop_Si")[T.otype] * h ** 2).sum()
    return E


def forces(atoms, T, p):
    x = torch.tensor(atoms.positions, requires_grad=True); E = energy(x, T, p)
    (gr,) = torch.autograd.grad(E, x); return E.item(), -gr.numpy()


def relax(atoms, p, T=None, gtol=1e-6):
    T = T or Topology(atoms); a = atoms.copy(); x0 = a.positions.ravel().copy()
    def fg(xf):
        x = torch.tensor(xf.reshape(-1, 3), requires_grad=True); E = energy(x, T, p)
        (gr,) = torch.autograd.grad(E, x); return E.item(), gr.numpy().ravel()
    r = minimize(fg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=20000, gtol=gtol))
    a.positions = r.x.reshape(-1, 3); a.info["E_vff"] = r.fun; return a
