# -*- coding: utf-8 -*-
"""
Estabilidad de taludes por reducción de resistencia al corte (c-phi reduction)
con elementos finitos elastoplásticos 2D y CALFEM para Python
------------------------------------------------------------------------------
Probado para: Python 3.9.21, calfem-python 3.6.13 (numpy, scipy, matplotlib)

Método (Griffiths & Lane, 1999; Smith & Griffiths, "Programming the FEM"):
  * Deformación plana, cuadriláteros de 8 nodos (Q8) con integración
    reducida 2x2.
  * Material elástico-perfectamente plástico de Mohr-Coulomb, flujo no
    asociado (ángulo de dilatancia psi).
  * Carga: peso propio (gravedad) aplicado de una vez.
  * Algoritmo viscoplástico: la rigidez elástica K se factoriza una sola vez
    y la plasticidad entra como fuerzas de cuerpo que se iteran.
  * Reducción de resistencia:  c_f = c/SRF,  tan(phi_f) = tan(phi)/SRF.
    El factor de seguridad FS es el SRF a partir del cual el algoritmo no
    converge en 'max_iter' iteraciones (falla = no convergencia), y los
    desplazamientos crecen bruscamente.
  * CALFEM se usa para el ensamblaje (assem) y la solución elástica con
    apoyos (solveq). Las rutinas del elemento Q8 y de Mohr-Coulomb se
    escriben aquí, en el mismo estilo que los elementos de CALFEM
    (CALFEM no incluye Q8 ni plasticidad de Mohr-Coulomb).

Ejemplo por defecto: ejemplo 1 de Griffiths & Lane (1999), talud 2:1,
H = 10 m, c' = 10 kPa, phi' = 20°, gamma = 20 kN/m³, E = 1e5 kPa, nu = 0.3,
psi = 0. FS de referencia: 1.38 (Bishop y Morgenstern), aprox. 1.4 (MEF).

Unidades: kN, m, kPa.
Convención de signos: tracción positiva.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import calfem.core as cfc

# ----------------------------------------------------------------------------
# 1. Datos de entrada
# ----------------------------------------------------------------------------
# Geometría (talud sobre un estrato de cimentación)
H = 10.0          # altura del talud [m]
pend = 2.0        # pendiente horizontal:vertical (2:1 -> 26.57°)
Hf = 10.0         # espesor del terreno bajo el pie del talud [m]
Lc = 12.0         # longitud de la coronación (a la izquierda) [m]
Lp = 18.0         # longitud del terreno al pie (a la derecha) [m]

# Material (Mohr-Coulomb)
E = 1.0e5         # módulo de Young [kPa]
nu = 0.3          # coeficiente de Poisson
gamma = 20.0      # peso específico [kN/m³]
c = 10.0          # cohesión [kPa]
phi = 20.0        # ángulo de fricción [°]
psi = 0.0         # ángulo de dilatancia [°]

# Malla (número de elementos)
nx_c, nx_t, nx_p = 6, 10, 9      # columnas: coronación, talud, pie
ny = 10                          # filas (en vertical)

# Parámetros numéricos
tol = 1.0e-4      # tolerancia de convergencia en desplazamientos
max_iter = 1000   # iteraciones máximas (si se alcanzan = falla)
srf_ini = 0.8     # primer factor de reducción
dsrf = 0.1        # paso del barrido inicial de SRF
precision = 0.01  # precisión final del FS (bisección)

# ----------------------------------------------------------------------------
# 2. Malla estructurada de elementos Q8
# ----------------------------------------------------------------------------
x_c = Lc
x_t = Lc + pend * H
Ltot = x_t + Lp


def y_sup(x):
    """Cota de la superficie del terreno en x."""
    return np.where(x <= x_c, Hf + H,
                    np.where(x >= x_t, Hf, Hf + H - (x - x_c) / pend))


# Coordenadas x de las columnas de la "semi-rejilla" (incluye nodos intermedios)
xs = np.concatenate((np.linspace(0, x_c, 2 * nx_c + 1)[:-1],
                     np.linspace(x_c, x_t, 2 * nx_t + 1)[:-1],
                     np.linspace(x_t, Ltot, 2 * nx_p + 1)))
nx = nx_c + nx_t + nx_p
NI, NJ = 2 * nx + 1, 2 * ny + 1           # tamaño de la semi-rejilla

# Numeración: se omiten los puntos centrales de los elementos (no son nodos Q8)
idx = -np.ones((NI, NJ), dtype=int)
coords = []
for i in range(NI):
    for j in range(NJ):
        if i % 2 == 1 and j % 2 == 1:
            continue
        idx[i, j] = len(coords)
        coords.append((xs[i], y_sup(xs[i]) * j / (2 * ny)))
coords = np.array(coords)
nnod = len(coords)
ndof = 2 * nnod

# Conectividad Q8: esquinas antihorario (1,2,3,4) y nodos medios (5,6,7,8)
enod = []
for ie in range(nx):
    for je in range(ny):
        i0, j0 = 2 * ie, 2 * je
        enod.append([idx[i0, j0], idx[i0 + 2, j0], idx[i0 + 2, j0 + 2],
                     idx[i0, j0 + 2],
                     idx[i0 + 1, j0], idx[i0 + 2, j0 + 1], idx[i0 + 1, j0 + 2],
                     idx[i0, j0 + 1]])
enod = np.array(enod)
nel = len(enod)

# Edof al estilo CALFEM (1-based): [ux1, uy1, ux2, uy2, ...]
edof = np.zeros((nel, 16), dtype=int)
edof[:, 0::2] = 2 * enod + 1
edof[:, 1::2] = 2 * enod + 2
ex = coords[enod, 0]                       # (nel, 8)
ey = coords[enod, 1]

# Condiciones de contorno: base fija, laterales con rodillos (ux = 0)
bc = []
for n in range(nnod):
    x, y = coords[n]
    if abs(y) < 1e-9:
        bc += [2 * n + 1, 2 * n + 2]
    elif abs(x) < 1e-9 or abs(x - Ltot) < 1e-9:
        bc += [2 * n + 1]
bc = np.array(sorted(set(bc)))
libres = np.setdiff1d(np.arange(ndof), bc - 1)

print(f"Malla: {nel} elementos Q8, {nnod} nodos, {ndof} gdl")

# ----------------------------------------------------------------------------
# 3. Elemento Q8 de deformación plana (integración reducida 2x2)
# ----------------------------------------------------------------------------
# Matriz constitutiva elástica con 4 componentes [sx, sy, sz, txy]
D = E / ((1 + nu) * (1 - 2 * nu)) * np.array([
    [1 - nu, nu, nu, 0.0],
    [nu, 1 - nu, nu, 0.0],
    [nu, nu, 1 - nu, 0.0],
    [0.0, 0.0, 0.0, (1 - 2 * nu) / 2]])

g = 1.0 / np.sqrt(3.0)
gp = [(-g, -g), (g, -g), (g, g), (-g, g)]      # puntos de Gauss, peso 1
xi_n = np.array([-1, 1, 1, -1, 0, 1, 0, -1], dtype=float)
eta_n = np.array([-1, -1, 1, 1, -1, 0, 1, 0], dtype=float)


def q8_funciones(xi, eta):
    """Funciones de forma Q8 (serendipity) y sus derivadas naturales."""
    N = np.zeros(8)
    dN = np.zeros((2, 8))
    for k in range(8):
        a, b = xi_n[k], eta_n[k]
        if k < 4:                                     # esquinas
            N[k] = 0.25 * (1 + a * xi) * (1 + b * eta) * (a * xi + b * eta - 1)
            dN[0, k] = 0.25 * a * (1 + b * eta) * (2 * a * xi + b * eta)
            dN[1, k] = 0.25 * b * (1 + a * xi) * (a * xi + 2 * b * eta)
        elif a == 0:                                  # medios en eta = ±1
            N[k] = 0.5 * (1 - xi**2) * (1 + b * eta)
            dN[0, k] = -xi * (1 + b * eta)
            dN[1, k] = 0.5 * b * (1 - xi**2)
        else:                                         # medios en xi = ±1
            N[k] = 0.5 * (1 + a * xi) * (1 - eta**2)
            dN[0, k] = 0.5 * a * (1 - eta**2)
            dN[1, k] = -eta * (1 + a * xi)
    return N, dN


def plani8_bmat(exe, eye):
    """
    Matrices B (4x16), funciones N y det(J)·peso en los 4 puntos de Gauss
    de un elemento Q8. Deformaciones: [ex, ey, ez(=0), gxy].
    """
    Bs, Ns, w = [], [], []
    XY = np.column_stack((exe, eye))
    for xi, eta in gp:
        N, dN = q8_funciones(xi, eta)
        J = dN @ XY
        detJ = np.linalg.det(J)
        dNxy = np.linalg.solve(J, dN)
        B = np.zeros((4, 16))
        B[0, 0::2] = dNxy[0]
        B[1, 1::2] = dNxy[1]
        B[3, 0::2] = dNxy[1]
        B[3, 1::2] = dNxy[0]
        Bs.append(B)
        Ns.append(N)
        w.append(detJ)
    return np.array(Bs), np.array(Ns), np.array(w)


# Precalcular B y pesos de todos los elementos
Ball = np.zeros((nel, 4, 4, 16))
Nall = np.zeros((nel, 4, 8))
Wall = np.zeros((nel, 4))
for e in range(nel):
    Ball[e], Nall[e], Wall[e] = plani8_bmat(ex[e], ey[e])
if np.any(Wall <= 0):
    raise RuntimeError("Jacobiano no positivo: revisa la malla")

# ----------------------------------------------------------------------------
# 4. Rigidez elástica (assem de CALFEM) y cargas de gravedad
# ----------------------------------------------------------------------------
K = np.zeros((ndof, ndof))
f_grav = np.zeros((ndof, 1))
for e in range(nel):
    Ke = np.einsum("gji,jk,gkl,g->il", Ball[e], D, Ball[e], Wall[e])
    fe = np.zeros(16)
    fe[1::2] = -gamma * np.einsum("gk,g->k", Nall[e], Wall[e])
    K, f_grav = cfc.assem(edof[e], K, Ke, f_grav, fe.reshape(-1, 1))
f_grav = np.asarray(f_grav).ravel()

# Solución elástica con solveq de CALFEM (comprobación y valor de referencia)
a_el, r_el = cfc.solveq(K, f_grav.reshape(-1, 1), bc)
a_el = np.asarray(a_el).ravel()
print(f"Peso total = {-f_grav.sum():.1f} kN/m, "
      f"reacción vertical = {np.asarray(r_el).ravel()[1::2].sum():.1f} kN/m")
print(f"Asiento elástico máximo = {abs(a_el[1::2]).max()*1e3:.2f} mm")

# Factorización única de la rigidez de los gdl libres (se reutiliza miles de veces)
K_ff = sp.csc_matrix(K[np.ix_(libres, libres)])
lu = spla.splu(K_ff)


def resolver(f):
    u = np.zeros(ndof)
    u[libres] = lu.solve(f[libres])
    return u


# ----------------------------------------------------------------------------
# 5. Mohr-Coulomb: invariantes, función de fluencia y potencial plástico
# ----------------------------------------------------------------------------
def invariantes(s):
    """s: (n,4) = [sx, sy, sz, txy]. Devuelve sm, dsbar, theta (Lode)."""
    sx, sy, sz, txy = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    sm = (sx + sy + sz) / 3.0
    dsbar = np.sqrt((sx - sy)**2 + (sy - sz)**2 + (sz - sx)**2
                    + 6.0 * txy**2) / np.sqrt(2.0)
    dx, dy, dz = sx - sm, sy - sm, sz - sm
    J3 = dx * dy * dz - dz * txy**2
    with np.errstate(divide="ignore", invalid="ignore"):
        sine = np.where(dsbar > 1e-12, -13.5 * J3 / dsbar**3, 0.0)
    theta = np.arcsin(np.clip(sine, -1.0, 1.0)) / 3.0
    return sm, dsbar, theta


def mohr_coulomb(s, phi_r, c_r):
    """F = sm·sin(phi) + dsbar·(cos(th)/sqrt3 - sin(th)·sin(phi)/3) - c·cos(phi)."""
    sm, dsbar, th = invariantes(s)
    return (sm * np.sin(phi_r)
            + dsbar * (np.cos(th) / np.sqrt(3.0) - np.sin(th) * np.sin(phi_r) / 3.0)
            - c_r * np.cos(phi_r))


def grad_potencial(s, psi_r):
    """dQ/dsigma por diferencias centrales (Q = Mohr-Coulomb con psi y c = 0)."""
    sm, dsbar, _ = invariantes(s)
    h = 1e-6 * (np.abs(sm) + dsbar + 1.0)
    dQ = np.zeros_like(s)
    for k in range(4):
        sp_, sm_ = s.copy(), s.copy()
        sp_[:, k] += h
        sm_[:, k] -= h
        dQ[:, k] = (mohr_coulomb(sp_, psi_r, 0.0)
                    - mohr_coulomb(sm_, psi_r, 0.0)) / (2 * h)
    return dQ


# ----------------------------------------------------------------------------
# 6. Análisis viscoplástico para un SRF dado
# ----------------------------------------------------------------------------
def analizar(srf):
    """Devuelve (convergió, iteraciones, u, evpt) para el factor srf."""
    c_f = c / srf
    phi_f = np.arctan(np.tan(np.radians(phi)) / srf)
    psi_f = np.arctan(np.tan(np.radians(psi)) / srf)
    # paso de "tiempo" crítico del algoritmo viscoplástico (Smith & Griffiths)
    dt = 4 * (1 + nu) * (1 - 2 * nu) / (E * (1 - 2 * nu + np.sin(phi_f)**2))

    evpt = np.zeros((nel, 4, 4))          # deformación viscoplástica acumulada
    u_old = np.zeros(ndof)
    for it in range(1, max_iter + 1):
        # fuerzas de cuerpo por deformación plástica total: int(B^T D evpt)
        s_vp = evpt @ D.T
        fe = np.einsum("egji,egj,eg->ei", Ball, s_vp, Wall)
        f_vp = np.zeros(ndof)
        np.add.at(f_vp, edof - 1, fe)
        u = resolver(f_grav + f_vp)

        # convergencia en desplazamientos
        conv = (np.max(np.abs(u - u_old)) / max(np.max(np.abs(u)), 1e-30)) < tol
        u_old = u

        # tensiones y actualización viscoplástica en puntos de Gauss
        eps = np.einsum("egij,ej->egi", Ball, u[edof - 1])
        sig = (eps - evpt) @ D.T
        s_flat = sig.reshape(-1, 4)
        F = mohr_coulomb(s_flat, phi_f, c_f)
        pl = F > 0.0
        if np.any(pl):
            erate = grad_potencial(s_flat[pl], psi_f) * F[pl, None]
            ev = evpt.reshape(-1, 4)
            ev[pl] += erate * dt
            evpt = ev.reshape(nel, 4, 4)
        if conv and it > 1:
            return True, it, u, evpt
    return False, max_iter, u, evpt


# ----------------------------------------------------------------------------
# 7. Búsqueda del factor de seguridad
# ----------------------------------------------------------------------------
print(f"\n{'SRF':>6} {'iter':>6} {'umax [mm]':>11}  estado")
curva = []                                 # (SRF, umax) de soluciones convergidas
srf = srf_ini
ult_ok, prim_falla = None, None
resultados = {}

# 7a. Barrido ascendente hasta la primera falla
while prim_falla is None:
    ok, nit, u, evpt = analizar(srf)
    umax = np.max(np.hypot(u[0::2], u[1::2]))
    print(f"{srf:6.3f} {nit:6d} {umax*1e3:11.2f}  "
          f"{'converge' if ok else 'FALLA (no converge)'}")
    resultados[round(srf, 6)] = (ok, u, evpt)
    if ok:
        curva.append((srf, umax))
        ult_ok = srf
        srf += dsrf
    else:
        prim_falla = srf
        if ult_ok is None:
            raise RuntimeError("Falla ya con srf_ini: reduce srf_ini.")

# 7b. Bisección entre el último SRF estable y el primero que falla
lo, hi = ult_ok, prim_falla
while hi - lo > precision:
    srf = 0.5 * (lo + hi)
    ok, nit, u, evpt = analizar(srf)
    umax = np.max(np.hypot(u[0::2], u[1::2]))
    print(f"{srf:6.3f} {nit:6d} {umax*1e3:11.2f}  "
          f"{'converge' if ok else 'FALLA (no converge)'}")
    resultados[round(srf, 6)] = (ok, u, evpt)
    if ok:
        curva.append((srf, umax))
        lo = srf
    else:
        hi = srf

FS = 0.5 * (lo + hi)
print(f"\nFactor de seguridad FS ≈ {FS:.2f}  (entre {lo:.3f} y {hi:.3f})")

# ----------------------------------------------------------------------------
# 8. Resultados gráficos
# ----------------------------------------------------------------------------
# El mecanismo se ve en el INCREMENTO entre el último SRF estable (lo) y el
# primero que falla (hi): ahí se concentra la deformación en la superficie
# de deslizamiento. (Los valores totales incluyen la plastificación inicial
# por peso propio, que en el terreno de cimentación es difusa.)
_, u_hi, evpt_hi = resultados[round(hi, 6)]
_, u_lo, evpt_lo = resultados[round(lo, 6)]
u_f = u_hi - u_lo
dev = evpt_hi - evpt_lo
ev = dev - dev[..., [0, 1, 2]].mean(axis=-1, keepdims=True) * \
    np.array([1, 1, 1, 0])
eq_p = np.sqrt(2.0 / 3.0 * (ev[..., 0]**2 + ev[..., 1]**2 + ev[..., 2]**2
                            + 0.5 * ev[..., 3]**2))       # deformación plástica eq.
eq_el = eq_p.mean(axis=1)                                 # promedio por elemento

orden = [0, 4, 1, 5, 2, 6, 3, 7]                          # contorno del Q8
poly = [np.column_stack((ex[e, orden], ey[e, orden])) for e in range(nel)]

fig, ax = plt.subplots(2, 2, figsize=(13, 8))

# (a) Malla
pc = PolyCollection(poly, facecolor="none", edgecolor="k", lw=0.4)
ax[0, 0].add_collection(pc)
ax[0, 0].plot(coords[:, 0], coords[:, 1], "k.", ms=1.5)
ax[0, 0].set_title(f"Malla: {nel} elementos Q8")

# (b) Malla deformada en la falla (escalada)
esc = 0.15 * H / max(np.max(np.hypot(u_f[0::2], u_f[1::2])), 1e-30)
xd = coords[:, 0] + esc * u_f[0::2]
yd = coords[:, 1] + esc * u_f[1::2]
poly_d = [np.column_stack((xd[enod[e, orden]], yd[enod[e, orden]]))
          for e in range(nel)]
ax[0, 1].add_collection(PolyCollection(poly, facecolor="none",
                                       edgecolor="0.8", lw=0.4))
ax[0, 1].add_collection(PolyCollection(poly_d, facecolor="none",
                                       edgecolor="b", lw=0.5))
ax[0, 1].set_title(f"Incremento de desplazamiento SRF {lo:.3f} → {hi:.3f} (escalado)")

# (c) Deformación plástica equivalente: superficie de deslizamiento
pcp = PolyCollection(poly, array=eq_el, cmap="hot_r", edgecolor="none")
ax[1, 0].add_collection(pcp)
fig.colorbar(pcp, ax=ax[1, 0], label="incremento de def. plástica equivalente")
ax[1, 0].set_title("Superficie de deslizamiento (incremento plástico)")

# (d) Curva SRF - desplazamiento máximo
cv = np.array(sorted(curva))
ax[1, 1].plot(cv[:, 0], cv[:, 1] * 1e3, "bo-")
ax[1, 1].axvline(FS, color="r", ls="--", label=f"FS ≈ {FS:.2f}")
ax[1, 1].set_xlabel("Factor de reducción de resistencia SRF")
ax[1, 1].set_ylabel("Desplazamiento máximo [mm]")
ax[1, 1].set_title("SRF – desplazamiento (soluciones convergidas)")
ax[1, 1].legend()
ax[1, 1].grid(True)

for a_ in (ax[0, 0], ax[0, 1], ax[1, 0]):
    a_.set_xlim(-1, Ltot + 1)
    a_.set_ylim(-1, Hf + H + 2)
    a_.set_aspect("equal")
    a_.set_xlabel("x [m]")
    a_.set_ylabel("y [m]")

plt.tight_layout()
plt.show()
