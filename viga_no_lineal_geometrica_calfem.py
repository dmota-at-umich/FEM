# -*- coding: utf-8 -*-
"""
Deflexión elástica NO LINEAL (grandes desplazamientos) de una viga con CALFEM
-----------------------------------------------------------------------------
Probado para: Python 3.9.21, calfem-python 3.6.13 (numpy, matplotlib)

Modelo:
  * Material elástico lineal (E constante): la no linealidad es GEOMÉTRICA
    (grandes desplazamientos y grandes rotaciones, deformaciones pequeñas).
  * Elemento viga 2D corrotacional (Crisfield): en cada elemento se separa el
    movimiento de sólido rígido y se aplica la teoría lineal de vigas sobre la
    parte deformacional, en un sistema local que gira con el elemento.
  * Solución: control de carga incremental + Newton-Raphson completo con
    la matriz de rigidez tangente (material + geométrica).
  * CALFEM se usa para la solución lineal de referencia (beam2e), el
    ensamblaje (assem) y la solución de los sistemas con apoyos (solveq).

Casos ("caso"):
  "voladizo_P"  : voladizo con carga vertical P en el extremo libre.
                  Se compara con la solución exacta de la elástica (Mattiasson).
  "voladizo_M"  : voladizo con momento M en el extremo. Solución exacta: la
                  viga se curva en un arco de radio EI/M; con M = 2*pi*EI/L
                  se cierra en una circunferencia completa.
  "biapoyada"   : viga con dos apoyos articulados fijos (sin desplazamiento
                  horizontal) y carga central. Aparece tracción axial
                  (efecto membrana) y la viga se rigidiza respecto a la
                  solución lineal.

Unidades SI: N, m, Pa.
"""

import numpy as np
import matplotlib.pyplot as plt
import calfem.core as cfc

# ----------------------------------------------------------------------------
# 1. Datos de entrada
# ----------------------------------------------------------------------------
caso = "voladizo_P"   # "voladizo_P" | "voladizo_M" | "biapoyada"
L = 2.0               # longitud [m]
b = 0.05              # ancho de la sección [m]
h = 0.01              # canto de la sección [m] (viga esbelta)
E = 210e9             # módulo de Young [Pa]
nel = 20              # número de elementos (par)
n_pasos = 40          # incrementos de carga
tol = 1e-9            # tolerancia relativa del residuo
tol_u = 1e-12         # tolerancia relativa de la corrección de desplazamientos
max_iter = 30         # iteraciones de Newton por incremento

A = b * h
I = b * h**3 / 12.0
EA = E * A
EI = E * I

# Carga máxima de cada caso (en forma adimensional)
if caso == "voladizo_P":
    carga_max = 10.0 * EI / L**2          # P L^2 / EI = 10
elif caso == "voladizo_M":
    carga_max = 2.0 * np.pi * EI / L      # cierra la viga en un círculo
elif caso == "biapoyada":
    carga_max = 5.0 * EI / L**2           # P L^2 / EI = 5
else:
    raise ValueError("caso no válido")

# ----------------------------------------------------------------------------
# 2. Malla, Edof y condiciones de contorno
# ----------------------------------------------------------------------------
nnod = nel + 1
ndof = 3 * nnod
X = np.linspace(0.0, L, nnod)              # coordenadas iniciales
Y = np.zeros(nnod)
dofs = np.arange(1, ndof + 1).reshape(nnod, 3)          # [ux, uy, theta]
edof = np.array([np.hstack((dofs[i], dofs[i + 1])) for i in range(nel)])

F = np.zeros(ndof)                          # vector de carga de referencia
if caso == "voladizo_P":
    bc = dofs[0].copy()                     # empotramiento en x = 0
    F[dofs[-1, 1] - 1] = -1.0               # fuerza vertical hacia abajo
    nodo_ctrl = nnod - 1
elif caso == "voladizo_M":
    bc = dofs[0].copy()
    F[dofs[-1, 2] - 1] = 1.0                # momento antihorario en el extremo
    nodo_ctrl = nnod - 1
else:  # biapoyada con apoyos fijos
    bc = np.array([dofs[0, 0], dofs[0, 1], dofs[-1, 0], dofs[-1, 1]])
    F[dofs[nel // 2, 1] - 1] = -1.0         # carga central hacia abajo
    nodo_ctrl = nel // 2

libres = np.setdiff1d(np.arange(ndof), bc - 1)


# ----------------------------------------------------------------------------
# 3. Elemento viga corrotacional 2D
# ----------------------------------------------------------------------------
def angulo(x):
    """Lleva un ángulo al intervalo (-pi, pi]."""
    return np.arctan2(np.sin(x), np.cos(x))


def beam2cr(ex0, ey0, ed):
    """
    Elemento viga corrotacional (Euler-Bernoulli, 2D).
    ex0, ey0 : coordenadas iniciales de los nodos [x1, x2], [y1, y2]
    ed       : desplazamientos del elemento [u1, v1, th1, u2, v2, th2]
    Devuelve : Kt (6x6) rigidez tangente, fint (6) fuerzas internas,
               es = [N, M1, M2] esfuerzos locales.
    """
    dx0 = ex0[1] - ex0[0]
    dy0 = ey0[1] - ey0[0]
    L0 = np.hypot(dx0, dy0)

    # Geometría actual
    dx = dx0 + ed[3] - ed[0]
    dy = dy0 + ed[4] - ed[1]
    Ln = np.hypot(dx, dy)
    c, s = dx / Ln, dy / Ln

    # Rotación de sólido rígido de la cuerda respecto a la posición inicial
    alfa = np.arctan2(dx0 * dy - dy0 * dx, dx0 * dx + dy0 * dy)

    # Desplazamientos deformacionales locales
    u_l = Ln - L0
    th1 = angulo(ed[2] - alfa)
    th2 = angulo(ed[5] - alfa)

    # Rigidez local (la misma de la viga lineal de beam2e, en forma reducida)
    Kl = np.array([[EA / L0, 0.0, 0.0],
                   [0.0, 4 * EI / L0, 2 * EI / L0],
                   [0.0, 2 * EI / L0, 4 * EI / L0]])
    ql = Kl @ np.array([u_l, th1, th2])     # [N, M1, M2]
    N, M1, M2 = ql

    # Matriz de transformación B (variación de [u_l, th1, th2])
    r = np.array([-c, -s, 0.0, c, s, 0.0])
    z = np.array([s, -c, 0.0, -s, c, 0.0])
    B = np.vstack((r,
                   np.array([0, 0, 1, 0, 0, 0]) - z / Ln,
                   np.array([0, 0, 0, 0, 0, 1]) - z / Ln))

    fint = B.T @ ql
    Kt = (B.T @ Kl @ B
          + N / Ln * np.outer(z, z)
          + (M1 + M2) / Ln**2 * (np.outer(r, z) + np.outer(z, r)))
    return Kt, fint, ql


def ensamblar(a):
    """Rigidez tangente global y vector de fuerzas internas."""
    K = np.zeros((ndof, ndof))
    fint = np.zeros(ndof)
    esf = np.zeros((nel, 3))
    for e in range(nel):
        idx = edof[e] - 1
        ex0 = [X[e], X[e + 1]]                  # coordenadas iniciales
        ey0 = [Y[e], Y[e + 1]]
        Kt, fe, ql = beam2cr(ex0, ey0, a[idx])
        K = cfc.assem(edof[e], K, Kt)
        fint[idx] += fe
        esf[e] = ql
    return K, fint, esf


# ----------------------------------------------------------------------------
# 4. Solución lineal de referencia con beam2e (teoría de pequeños desplazamientos)
# ----------------------------------------------------------------------------
K_lin = np.zeros((ndof, ndof))
for e in range(nel):
    ex = [X[e], X[e + 1]]
    ey = [Y[e], Y[e + 1]]
    Ke = cfc.beam2e(ex, ey, [E, A, I])
    K_lin = cfc.assem(edof[e], K_lin, Ke)
a_lin_unit, _ = cfc.solveq(K_lin, F.reshape(-1, 1), bc)
a_lin_unit = np.asarray(a_lin_unit).ravel()     # desplazamientos para carga = 1

# ----------------------------------------------------------------------------
# 5. Análisis no lineal: carga incremental + Newton-Raphson
# ----------------------------------------------------------------------------
a = np.zeros(ndof)
historia = [(0.0, 0.0, 0.0)]        # (carga, ux, uy) en el nodo de control
deformadas = []
guardar = set(np.linspace(0, n_pasos, 5).astype(int)[1:])

print(f"Caso: {caso}   EI = {EI:.4g} N·m²   carga máx = {carga_max:.4g}")
print(f"{'paso':>4} {'carga':>12} {'iter':>5} {'ux/L':>9} {'uy/L':>9}")

for paso in range(1, n_pasos + 1):
    lam = carga_max * paso / n_pasos
    f_ext = lam * F
    convergio = False
    for it in range(1, max_iter + 1):
        K, fint, esf = ensamblar(a)
        R = f_ext - fint                                   # residuo
        norma = np.linalg.norm(R[libres]) / max(np.linalg.norm(f_ext[libres]), 1e-30)
        if norma < tol:
            convergio = True
            break
        da, _ = cfc.solveq(K, R.reshape(-1, 1), bc)        # incremento de Newton
        da = np.asarray(da).ravel()
        a = a + da
        # segundo criterio: corrección de desplazamientos despreciable
        # (útil cuando EA >> EI y el residuo se estanca por redondeo)
        if np.linalg.norm(da) < tol_u * max(np.linalg.norm(a), 1e-30):
            convergio = True
            K, fint, esf = ensamblar(a)
            break
    if not convergio:
        print(f"Paso {paso}: Newton no converge (residuo {norma:.2e}). "
              "Aumenta n_pasos.")
        break
    ux = a[dofs[nodo_ctrl, 0] - 1]
    uy = a[dofs[nodo_ctrl, 1] - 1]
    historia.append((lam, ux, uy))
    if paso in guardar:
        deformadas.append((lam, a.copy()))
    print(f"{paso:4d} {lam:12.5g} {it - 1:5d} {ux / L:9.5f} {uy / L:9.5f}")

historia = np.array(historia)

# ----------------------------------------------------------------------------
# 6. Comparación con soluciones exactas
# ----------------------------------------------------------------------------
if caso == "voladizo_P":
    # Solución exacta de la elástica (Mattiasson, 1981): PL^2/EI -> (-ux/L, -uy/L)
    ref = {1: (0.05643, 0.30172), 2: (0.16064, 0.49346), 3: (0.25442, 0.60325),
           4: (0.32894, 0.66996), 5: (0.38763, 0.71379), 10: (0.55500, 0.81061)}
    print("\nPL²/EI   -ux/L FEM   exacta    -uy/L FEM   exacta    uy lineal/L")
    for k, (uxr, uyr) in ref.items():
        i = np.argmin(np.abs(historia[:, 0] * L**2 / EI - k))
        if abs(historia[i, 0] * L**2 / EI - k) < 1e-6:
            print(f"{k:6d} {-historia[i, 1] / L:11.5f} {uxr:9.5f} "
                  f"{-historia[i, 2] / L:11.5f} {uyr:9.5f} {k / 3:11.5f}")

elif caso == "voladizo_M":
    M = historia[-1, 0]
    R_arco = EI / M
    th = M * L / EI
    print(f"\nMomento final ML/EI = {th:.4f}")
    print(f"ux exacto = {R_arco * np.sin(th) - L: .6f}  FEM = {historia[-1, 1]: .6f}")
    print(f"uy exacto = {R_arco * (1 - np.cos(th)): .6f}  FEM = {historia[-1, 2]: .6f}")

else:
    uy_lin = historia[-1, 0] * a_lin_unit[dofs[nodo_ctrl, 1] - 1]
    print(f"\nFlecha central: no lineal = {historia[-1, 2]*1e3:.2f} mm, "
          f"lineal = {uy_lin*1e3:.2f} mm")
    print(f"Fuerza axial (tracción) en la viga: N = {esf[0, 0]/1e3:.2f} kN")

# ----------------------------------------------------------------------------
# 7. Gráficas
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# Deformadas (en coordenadas reales, sin escalar)
ax[0].plot(X, Y, "k--", lw=1, label="inicial")
for lam, ad in deformadas:
    xd = X + ad[dofs[:, 0] - 1]
    yd = Y + ad[dofs[:, 1] - 1]
    ax[0].plot(xd, yd, "o-", ms=2, label=f"carga = {lam:.3g}")
ad_lin = carga_max * a_lin_unit
if caso != "voladizo_M":
    ax[0].plot(X + ad_lin[dofs[:, 0] - 1], Y + ad_lin[dofs[:, 1] - 1],
               "r:", label="lineal (beam2e), carga máx")
if caso != "biapoyada":          # en la biapoyada la flecha es pequeña frente a L
    ax[0].set_aspect("equal")
ax[0].set_xlabel("x [m]")
ax[0].set_ylabel("y [m]")
ax[0].set_title("Deformadas (grandes desplazamientos)")
ax[0].legend(fontsize=8)
ax[0].grid(True)

# Curva carga-desplazamiento del nodo de control
if caso == "voladizo_M":
    car = historia[:, 0] * L / EI
    etiqueta = "ML/EI"
else:
    car = historia[:, 0] * L**2 / EI
    etiqueta = "PL²/EI"
ax[1].plot(-historia[:, 2] / L, car, "b.-", label="-uy/L no lineal")
ax[1].plot(-historia[:, 1] / L, car, "g.-", label="-ux/L no lineal")
uy_lin_unit = a_lin_unit[dofs[nodo_ctrl, 1] - 1]
if caso != "voladizo_M":
    ax[1].plot(-historia[:, 0] * uy_lin_unit / L, car, "r--", label="-uy/L lineal")
if caso == "voladizo_P":
    k_ref = np.array(list(ref.keys()))
    v_ref = np.array(list(ref.values()))
    ax[1].plot(v_ref[:, 1], k_ref, "ks", mfc="none", label="exacta uy (Mattiasson)")
    ax[1].plot(v_ref[:, 0], k_ref, "k^", mfc="none", label="exacta ux (Mattiasson)")
ax[1].set_xlabel("desplazamiento / L")
ax[1].set_ylabel(etiqueta)
ax[1].set_title("Carga – desplazamiento del nodo de control")
ax[1].legend(fontsize=8)
ax[1].grid(True)

plt.tight_layout()
plt.show()
