# -*- coding: utf-8 -*-
"""
Flujo incompresible 2D alrededor de un cilindro (Navier-Stokes) con CALFEM
--------------------------------------------------------------------------
Probado para: Python 3.9.21, calfem-python 3.6.13 (numpy, scipy, matplotlib)

Problema de referencia: benchmark DFG de Schäfer & Turek (1996)
  * Canal 2.2 x 0.41 m, cilindro de diámetro D = 0.1 m centrado en (0.2, 0.2)
    (ligeramente asimétrico: induce sustentación y el desprendimiento).
  * Fluido: rho = 1, nu = 1e-3.  Entrada parabólica u = 4 Um y (H-y) / H².
  * Paredes y cilindro: no deslizamiento. Salida: "do-nothing" (tracción nula).
  * modo = "estacionario": caso 2D-1, Um = 0.3, Re = 20.
        Referencia: Cd = 5.5795, Cl = 0.0106, Δp = 0.1175
  * modo = "transitorio": caso 2D-2, Um = 1.5, Re = 100 (zona de vórtices).
        Referencia: Cd_max = 3.2299, Cl_max = 1.0027, Strouhal St = 0.3

Formulación (MEF):
  * Elementos triangulares Taylor-Hood P2-P1 (velocidad cuadrática, presión
    lineal), estables para flujo incompresible. Geometría isoparamétrica
    (los lados sobre el cilindro son curvos).
  * Estacionario: método de Newton completo, partiendo de la solución de Stokes.
  * Transitorio: BDF2 con convección extrapolada (2u^n - u^(n-1)): un sistema
    lineal por paso de tiempo.
  * Fuerzas sobre el cilindro: con las REACCIONES r = K a - f en los gdl del
    cilindro (igual que las que devuelve solveq de CALFEM). Es el método
    variacional, más preciso que integrar tensiones en el contorno.

Uso de CALFEM:
  * Malla al estilo CALFEM: coord, edof (1-based), bc y bcVal.
  * solver = "denso": ensamblaje con cfc.assem y solución con cfc.solveq
    (matrices llenas; adecuado para la malla por defecto, ~5000 gdl).
  * solver = "disperso": mismo esquema con matrices dispersas de scipy
    (necesario para mallas finas y para el modo transitorio).
  CALFEM no incluye elementos de Navier-Stokes: el elemento P2-P1 (ns2p2p1e)
  se escribe aquí con la misma interfaz que los elementos de CALFEM.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import calfem.core as cfc

# ----------------------------------------------------------------------------
# 1. Datos de entrada
# ----------------------------------------------------------------------------
modo = "transitorio"      # "estacionario" (Re = 20) | "transitorio" (Re = 100)
solver = "denso"           # "denso" (cfc.assem + cfc.solveq) | "disperso" (scipy)

# Geometría del benchmark
Lc, H = 2.2, 0.41          # largo y alto del canal [m]
xc, yc, R = 0.2, 0.2, 0.05 # centro y radio del cilindro [m]
rho, nu = 1.0, 1.0e-3      # densidad y viscosidad cinemática

# Malla (O-grid alrededor del cilindro + bloque aguas abajo)
Nc = 40                    # divisiones sobre el cilindro (múltiplo de 8)
Nr = 8                     # capas radiales alrededor del cilindro
Nd = 20                    # columnas aguas abajo
g_rad = 1.25               # crecimiento del tamaño radial (finas junto al cilindro)
g_x = 1.08                 # crecimiento del tamaño en x aguas abajo

# Parámetros numéricos
tol_newton = 1e-10
max_newton = 20
dt = 0.005                 # paso de tiempo (transitorio) [s]
t_final = 8.0              # tiempo final (transitorio) [s]

if modo == "estacionario":
    Um = 0.3
else:
    Um = 1.5
    solver = "disperso"    # el transitorio necesita matrices dispersas
    Nc, Nr, Nd = 64, 12, 40  # malla más fina para resolver bien la estela
U_med = 2.0 * Um / 3.0     # velocidad media de entrada
D = 2 * R
Re = U_med * D / nu
print(f"Modo {modo}: Um = {Um}, Re = {Re:.0f}, solver = {solver}")

# ----------------------------------------------------------------------------
# 2. Malla P2 (triángulos de 6 nodos)
# ----------------------------------------------------------------------------
def malla_cilindro():
    """
    Genera una malla estructurada de triángulos P2.
    Se construye una rejilla de "doble resolución": los puntos de índice par
    son vértices y los de índice impar son nodos medios de los lados.
    Devuelve coord (nnod, 2) y tri (nel, 6) = [v1, v2, v3, m12, m23, m31].
    """
    nodos = {}
    coord = []

    def nodo(x, y):
        clave = (round(x, 10), round(y, 10))
        if clave not in nodos:
            nodos[clave] = len(coord)
            coord.append((x, y))
        return nodos[clave]

    def graduado(n, r):
        s = np.array([(r**j - 1) / (r**n - 1) if r != 1 else j / n
                      for j in range(n + 1)])
        d = np.zeros(2 * n + 1)               # incluye los puntos medios
        d[0::2] = s
        d[1::2] = 0.5 * (s[:-1] + s[1:])
        return d

    tri = []

    def agregar(G, K0, J0, nK):
        """Dos triángulos P2 del cuadrilátero con esquina (K0, J0)."""
        def P(K, J):
            return G[K % nK, J] if nK else G[K, J]
        a, b, c_, d = P(K0, J0), P(K0 + 2, J0), P(K0 + 2, J0 + 2), P(K0, J0 + 2)
        for (v, m) in (((a, b, c_), (P(K0 + 1, J0), P(K0 + 2, J0 + 1),
                                     P(K0 + 1, J0 + 1))),
                       ((a, c_, d), (P(K0 + 1, J0 + 1), P(K0 + 1, J0 + 2),
                                     P(K0, J0 + 1)))):
            tri.append(list(v) + list(m))

    # --- O-grid: del cilindro al cuadrado [0, H] x [0, H] ---
    nK = 2 * Nc
    srad = graduado(Nr, g_rad)
    G = np.zeros((nK, 2 * Nr + 1), dtype=int)
    for K in range(nK):
        t = K / nK
        th = -0.75 * np.pi + 2 * np.pi * t     # las esquinas del cuadrado
        Cx, Cy = xc + R * np.cos(th), yc + R * np.sin(th)
        s4 = 4 * t
        lado, q = int(np.floor(s4 + 1e-12)), s4 - np.floor(s4 + 1e-12)
        Bx, By = [(q * H, 0.0), (H, q * H), (H - q * H, H), (0.0, H - q * H)][lado]
        for J in range(2 * Nr + 1):
            if J == 0:
                x, y = Cx, Cy                  # exactamente sobre el círculo
            else:
                x, y = Cx + srad[J] * (Bx - Cx), Cy + srad[J] * (By - Cy)
            G[K, J] = nodo(x, y)
    for k in range(Nc):
        for j in range(Nr):
            agregar(G, 2 * k, 2 * j, nK)

    # --- Bloque aguas abajo: [H, Lc] x [0, H] ---
    ny = Nc // 4
    xs = H + (Lc - H) * graduado(Nd, g_x)
    ys = np.linspace(0, H, 2 * ny + 1)
    G2 = np.zeros((2 * Nd + 1, 2 * ny + 1), dtype=int)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            G2[i, j] = nodo(x, y)
    for i in range(Nd):
        for j in range(ny):
            agregar(G2, 2 * i, 2 * j, 0)

    coord = np.array(coord)
    tri = np.array(tri)
    # orientación antihoraria
    for e in range(len(tri)):
        p = coord[tri[e, :3]]
        d1, d2 = p[1] - p[0], p[2] - p[0]
        area = d1[0] * d2[1] - d1[1] * d2[0]
        if area < 0:
            v1, v2, v3, m12, m23, m31 = tri[e]
            tri[e] = [v1, v3, v2, m31, m23, m12]
    return coord, tri


coord, tri = malla_cilindro()
nnod, nel = len(coord), len(tri)

# Numeración de gdl: velocidades (2 por nodo P2) y presión (1 por vértice)
vert = np.unique(tri[:, :3])
pnum = -np.ones(nnod, dtype=int)
pnum[vert] = np.arange(len(vert))
nv = 2 * nnod
ndof = nv + len(vert)

edof = np.zeros((nel, 15), dtype=int)                 # 1-based (CALFEM)
edof[:, 0:12:2] = 2 * tri + 1
edof[:, 1:12:2] = 2 * tri + 2
edof[:, 12:15] = nv + pnum[tri[:, :3]] + 1
print(f"Malla: {nel} triángulos P2-P1, {nnod} nodos, {ndof} gdl "
      f"({nv} de velocidad, {len(vert)} de presión)")

# ----------------------------------------------------------------------------
# 3. Condiciones de contorno (bc, bcVal al estilo CALFEM)
# ----------------------------------------------------------------------------
x, y = coord[:, 0], coord[:, 1]
eps = 1e-9
en_cil = np.abs(np.hypot(x - xc, y - yc) - R) < 1e-8
en_ent = x < eps
en_par = (y < eps) | (y > H - eps)

bc_list, bcv_list = [], []
for n in range(nnod):
    if en_ent[n]:
        bc_list += [2 * n + 1, 2 * n + 2]
        bcv_list += [4 * Um * y[n] * (H - y[n]) / H**2, 0.0]
    elif en_par[n] or en_cil[n]:
        bc_list += [2 * n + 1, 2 * n + 2]
        bcv_list += [0.0, 0.0]
bc = np.array(bc_list)
bcVal = np.array(bcv_list)
dof_cil_x = 2 * np.where(en_cil)[0]          # índices 0-based
dof_cil_y = dof_cil_x + 1

# ----------------------------------------------------------------------------
# 4. Elemento P2-P1 isoparamétrico: funciones de forma y cuadratura
# ----------------------------------------------------------------------------
# Cuadratura de Dunavant de 7 puntos (exacta hasta grado 5)
a1, b1 = 0.059715871789770, 0.470142064105115
a2, b2 = 0.797426985353087, 0.101286507323456
qp = np.array([[1/3, 1/3], [b1, b1], [a1, b1], [b1, a1],
               [b2, b2], [a2, b2], [b2, a2]])
qw = 0.5 * np.array([0.225] + [0.132394152788506] * 3
                    + [0.125939180544827] * 3)


def p2_forma(xi, eta):
    L1, L2, L3 = 1 - xi - eta, xi, eta
    N = np.array([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1),
                  4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1])
    dN = np.array([[1 - 4 * L1, 4 * L2 - 1, 0, 4 * (L1 - L2), 4 * L3, -4 * L3],
                   [1 - 4 * L1, 0, 4 * L3 - 1, -4 * L2, 4 * L2, 4 * (L1 - L3)]])
    return N, dN, np.array([L1, L2, L3])


Nq = np.zeros((7, 6))
dNq = np.zeros((7, 2, 6))
Lq = np.zeros((7, 3))
for g, (xi, eta) in enumerate(qp):
    Nq[g], dNq[g], Lq[g] = p2_forma(xi, eta)

# Jacobiano y derivadas cartesianas en cada punto de cuadratura
XY = coord[tri]                                        # (nel, 6, 2)
J = np.einsum("gaj,ejb->egab", dNq, XY)                # (nel, 7, 2, 2)
detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
if np.any(detJ <= 0):
    raise RuntimeError("Jacobiano no positivo: revisa la malla")
Jinv = np.linalg.inv(J)
dNxy = np.einsum("egab,gbj->egaj", Jinv, dNq)          # (nel, 7, 2, 6)
dNx, dNy = dNxy[:, :, 0, :], dNxy[:, :, 1, :]
W = detJ * qw                                          # (nel, 7)

# Matrices que no cambian: viscosa, masa y divergencia
Kvis = nu * np.einsum("eg,egi,egj->eij", W, dNx, dNx) \
    + nu * np.einsum("eg,egi,egj->eij", W, dNy, dNy)  # (nel, 6, 6)
Mel = np.einsum("eg,gi,gj->eij", W, Nq, Nq)
Bx = -np.einsum("eg,egi,gk->eik", W, dNx, Lq)          # (nel, 6, 3)
By = -np.einsum("eg,egi,gk->eik", W, dNy, Lq)

iu = np.arange(0, 12, 2)
iv = iu + 1
ip = np.arange(12, 15)


def ns2p2p1e(w=None, newton=None, mcoef=0.0, hist=None):
    """
    Matrices (Ke) y vectores (fe) de todos los elementos P2-P1.
      w      : velocidad convectiva nodal (nnod, 2) o None (Stokes)
      newton : velocidad u_k (nnod, 2) para el jacobiano de Newton, o None
      mcoef  : coeficiente de la matriz de masa (transitorio)
      hist   : velocidad (nnod, 2) que multiplica a la masa en el lado derecho
    Devuelve Ke (nel, 15, 15), fe (nel, 15).
    """
    Ke = np.zeros((nel, 15, 15))
    fe = np.zeros((nel, 15))
    A = Kvis + mcoef * Mel
    if w is not None:
        we = w[tri]                                    # (nel, 6, 2)
        wq = np.einsum("gj,ejc->egc", Nq, we)          # w en puntos de cuadratura
        adv = wq[..., 0:1] * dNx + wq[..., 1:2] * dNy  # (nel, 7, 6)
        A = A + np.einsum("eg,gi,egj->eij", W, Nq, adv)
    Ke[:, iu[:, None], iu] = A
    Ke[:, iv[:, None], iv] = A
    if newton is not None:
        ue = newton[tri]
        uq = np.einsum("gj,ejc->egc", Nq, ue)
        # gradiente de u_k en los puntos de cuadratura: G[a,b] = du_a/dx_b
        Gx = np.einsum("egj,ejc->egc", dNx, ue)        # du_c/dx
        Gy = np.einsum("egj,ejc->egc", dNy, ue)        # du_c/dy
        NN = np.einsum("eg,gi,gj->egij", W, Nq, Nq)
        Ke[:, iu[:, None], iu] += np.einsum("egij,eg->eij", NN, Gx[..., 0])
        Ke[:, iu[:, None], iv] += np.einsum("egij,eg->eij", NN, Gy[..., 0])
        Ke[:, iv[:, None], iu] += np.einsum("egij,eg->eij", NN, Gx[..., 1])
        Ke[:, iv[:, None], iv] += np.einsum("egij,eg->eij", NN, Gy[..., 1])
        # lado derecho de Newton: int N (u_k . grad) u_k
        conv = uq[..., 0:1] * Gx + uq[..., 1:2] * Gy   # (nel, 7, 2)
        fe[:, iu] += np.einsum("eg,gi,eg->ei", W, Nq, conv[..., 0])
        fe[:, iv] += np.einsum("eg,gi,eg->ei", W, Nq, conv[..., 1])
    if hist is not None:
        he = hist[tri]
        fe[:, iu] += np.einsum("eij,ej->ei", Mel, he[..., 0])
        fe[:, iv] += np.einsum("eij,ej->ei", Mel, he[..., 1])
    Ke[:, iu[:, None], ip] = Bx
    Ke[:, iv[:, None], ip] = By
    Ke[:, ip[:, None], iu] = np.transpose(Bx, (0, 2, 1))
    Ke[:, ip[:, None], iv] = np.transpose(By, (0, 2, 1))
    return Ke, fe


# ----------------------------------------------------------------------------
# 5. Ensamblaje y solución (CALFEM denso o scipy disperso)
# ----------------------------------------------------------------------------
filas = np.repeat(edof - 1, 15, axis=1).ravel()
cols = np.tile(edof - 1, (1, 15)).ravel()
libres = np.setdiff1d(np.arange(ndof), bc - 1)


def ensamblar_resolver(Ke, fe):
    """Ensambla K, f y resuelve con los apoyos. Devuelve a, r (como solveq)."""
    if solver == "denso":
        K = np.zeros((ndof, ndof))
        f = np.zeros((ndof, 1))
        for e in range(nel):
            K, f = cfc.assem(edof[e], K, Ke[e], f, fe[e].reshape(-1, 1))
        a, r = cfc.solveq(K, f, bc, bcVal)
        return np.asarray(a).ravel(), np.asarray(r).ravel()
    K = sp.coo_matrix((Ke.ravel(), (filas, cols)), shape=(ndof, ndof)).tocsr()
    f = np.zeros(ndof)
    np.add.at(f, edof - 1, fe)
    a = np.zeros(ndof)
    a[bc - 1] = bcVal
    rhs = f[libres] - K[libres][:, bc - 1] @ bcVal
    a[libres] = spla.spsolve(K[libres][:, libres].tocsc(), rhs)
    r = K @ a - f                                      # reacciones
    return a, r


def velocidad(a):
    return np.column_stack((a[0:nv:2], a[1:nv:2]))


def fuerzas(r):
    """Fuerza del fluido sobre el cilindro (= -reacción sobre el fluido)."""
    Fx = -np.sum(r[dof_cil_x])
    Fy = -np.sum(r[dof_cil_y])
    k = 2.0 / (rho * U_med**2 * D)
    return k * Fx, k * Fy


def presion_en(a, px, py):
    n = np.argmin(np.hypot(x - px, y - py) + 1e9 * (pnum < 0))
    return a[nv + pnum[n]]


# ----------------------------------------------------------------------------
# 6a. Caso estacionario: Stokes + Newton
# ----------------------------------------------------------------------------
if modo == "estacionario":
    t0 = time.time()
    a, r = ensamblar_resolver(*ns2p2p1e())                 # Stokes
    print(f"\n{'iter':>4} {'|du|/|u|':>11} {'Cd':>9} {'Cl':>9}")
    for it in range(1, max_newton + 1):
        u = velocidad(a)
        a_new, r = ensamblar_resolver(*ns2p2p1e(w=u, newton=u))
        cambio = np.linalg.norm(a_new - a) / np.linalg.norm(a_new)
        a = a_new
        Cd, Cl = fuerzas(r)
        print(f"{it:4d} {cambio:11.3e} {Cd:9.5f} {Cl:9.5f}")
        if cambio < tol_newton:
            break
    dp = presion_en(a, xc - R, yc) - presion_en(a, xc + R, yc)
    print(f"\nTiempo de cálculo: {time.time() - t0:.1f} s")
    print(f"{'':6}{'MEF':>10}{'Referencia':>12}")
    print(f"{'Cd':6}{Cd:10.4f}{5.5795:12.4f}")
    print(f"{'Cl':6}{Cl:10.4f}{0.010618:12.4f}")
    print(f"{'Δp':6}{dp:10.4f}{0.11752:12.4f}")

# ----------------------------------------------------------------------------
# 6b. Caso transitorio: BDF2 con convección extrapolada
# ----------------------------------------------------------------------------
else:
    t0 = time.time()
    a, r = ensamblar_resolver(*ns2p2p1e())                 # condición inicial: Stokes
    u_n = velocidad(a)
    u_nm1 = u_n.copy()
    n_pasos = int(round(t_final / dt))
    t_hist, cd_hist, cl_hist = [], [], []
    for n in range(1, n_pasos + 1):
        if n == 1:          # primer paso: Euler implícito
            Ke, fe = ns2p2p1e(w=u_n, mcoef=1.0 / dt, hist=u_n / dt)
        else:               # BDF2
            w = 2 * u_n - u_nm1
            Ke, fe = ns2p2p1e(w=w, mcoef=1.5 / dt,
                              hist=(4 * u_n - u_nm1) / (2 * dt))
        a, r = ensamblar_resolver(Ke, fe)
        u_nm1, u_n = u_n, velocidad(a)
        Cd, Cl = fuerzas(r)
        t_hist.append(n * dt)
        cd_hist.append(Cd)
        cl_hist.append(Cl)
        if n % 100 == 0:
            print(f"t = {n*dt:6.3f} s   Cd = {Cd:8.4f}   Cl = {Cl:8.4f}   "
                  f"({time.time() - t0:.0f} s)")
    t_hist, cd_hist, cl_hist = map(np.array, (t_hist, cd_hist, cl_hist))

    # Periodo de desprendimiento (último tercio de la simulación)
    m = t_hist > t_final * 2 / 3
    tt, cl = t_hist[m], cl_hist[m]
    cruces = tt[1:][(cl[:-1] < 0) & (cl[1:] >= 0)]
    if len(cruces) >= 2:
        f_desp = 1.0 / np.mean(np.diff(cruces))
        St = f_desp * D / U_med
    else:
        St = np.nan
    print(f"\n{'':10}{'MEF':>10}{'Referencia':>12}")
    print(f"{'Cd_max':10}{cd_hist[m].max():10.4f}{3.2299:12.4f}")
    print(f"{'Cl_max':10}{cl_hist[m].max():10.4f}{1.0027:12.4f}")
    print(f"{'Strouhal':10}{St:10.4f}{0.3:12.4f}")

# ----------------------------------------------------------------------------
# 7. Gráficas
# ----------------------------------------------------------------------------
u = velocidad(a)
vel = np.hypot(u[:, 0], u[:, 1])
p_nod = np.full(nnod, np.nan)
p_nod[vert] = a[nv + pnum[vert]]

# Triangulación lineal para graficar: cada P2 se divide en 4 subtriángulos
v1, v2, v3, m12, m23, m31 = tri.T
sub = np.vstack((np.column_stack((v1, m12, m31)), np.column_stack((m12, v2, m23)),
                 np.column_stack((m31, m23, v3)), np.column_stack((m12, m23, m31))))
T = mtri.Triangulation(x, y, sub)
Tp = mtri.Triangulation(x, y, tri[:, :3])

# Vorticidad nodal (promedio de los valores en los vértices de cada elemento)
vort = np.zeros(nnod)
cuenta = np.zeros(nnod)
for (xi, eta), nloc in zip([(0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5)],
                           range(6)):
    _, dN, _ = p2_forma(xi, eta)
    Jn = np.einsum("aj,ejb->eab", dN, XY)
    dn = np.einsum("eab,bj->eaj", np.linalg.inv(Jn), dN)
    ue = u[tri]
    w_e = (np.einsum("ej,ej->e", dn[:, 0], ue[..., 1])
           - np.einsum("ej,ej->e", dn[:, 1], ue[..., 0]))
    np.add.at(vort, tri[:, nloc], w_e)
    np.add.at(cuenta, tri[:, nloc], 1)
vort /= cuenta

circ = plt.Circle((xc, yc), R, color="0.3")
nfig = 4 if modo == "estacionario" else 5
fig, ax = plt.subplots(nfig, 1, figsize=(12, 2.6 * nfig))

ax[0].triplot(Tp, lw=0.3, color="k")
ax[0].set_title(f"Malla: {nel} triángulos P2-P1, {ndof} gdl")

c1 = ax[1].tricontourf(T, vel, 60, cmap="viridis")
fig.colorbar(c1, ax=ax[1], label="|u| [m/s]")
ax[1].set_title("Magnitud de la velocidad")

c2 = ax[2].tricontourf(Tp, p_nod, 60, cmap="coolwarm")
fig.colorbar(c2, ax=ax[2], label="p [Pa]")
ax[2].set_title("Presión")

vlim = np.percentile(np.abs(vort), 98)
c3 = ax[3].tricontourf(T, np.clip(vort, -vlim, vlim), 60, cmap="RdBu_r")
fig.colorbar(c3, ax=ax[3], label="ω [1/s]")
# líneas de corriente sobre una rejilla regular
gx, gy = np.meshgrid(np.linspace(0, Lc, 300), np.linspace(0, H, 60))
interp_u = mtri.LinearTriInterpolator(T, u[:, 0])
interp_v = mtri.LinearTriInterpolator(T, u[:, 1])
gu = interp_u(gx, gy)
gv = interp_v(gx, gy)
ax[3].streamplot(gx, gy, gu, gv, color="k", density=1.2, linewidth=0.5,
                 arrowsize=0.6)
ax[3].set_title("Vorticidad y líneas de corriente")

for a_ in ax[:4]:
    a_.add_patch(plt.Circle((xc, yc), R, color="0.3"))
    a_.set_aspect("equal")
    a_.set_xlim(0, Lc)
    a_.set_ylim(0, H)

if modo == "transitorio":
    ax[4].plot(t_hist, cd_hist, label="Cd")
    ax[4].plot(t_hist, cl_hist, label="Cl")
    ax[4].set_xlabel("t [s]")
    ax[4].set_title(f"Coeficientes de arrastre y sustentación (St = {St:.3f})")
    ax[4].legend()
    ax[4].grid(True)

plt.tight_layout()
plt.show()
