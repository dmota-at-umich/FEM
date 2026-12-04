# -*- coding: utf-8 -*-
"""
Deflexión elastoplástica de una viga con CALFEM para Python
-----------------------------------------------------------
Probado para: Python 3.9.21, calfem-python 3.6.13 (numpy, matplotlib)

Modelo:
  * Elementos viga Euler-Bernoulli 2D de CALFEM (beam2e).
  * Material elástico-perfectamente plástico (E, fy), sección rectangular b x h.
  * Plasticidad distribuida a nivel de sección mediante la relación exacta
    momento-curvatura de la sección rectangular:
        |M| <= My :  kappa = M / EI
        My < |M| < Mp :  M = My * (1.5 - 0.5 * (kappa_y/kappa)^2)
        Mp = 1.5 My  (momento plástico, factor de forma 1.5)
  * Solución no lineal: carga incremental + iteración con rigidez secante
    por elemento (EI_sec = M/kappa), válida para carga monótona.
  * Apoyos seleccionables: "simple", "empotrada" (empotrada-empotrada) o "voladizo".

Unidades SI: N, m, Pa.
"""

import numpy as np
import matplotlib.pyplot as plt
import calfem.core as cfc

# ----------------------------------------------------------------------------
# 1. Datos de entrada
# ----------------------------------------------------------------------------
L = 4.0            # longitud de la viga [m]
b = 0.10           # ancho de la sección [m]
h = 0.20           # canto de la sección [m]
E = 200e9          # módulo de Young [Pa]
fy = 250e6         # límite elástico [Pa]
apoyos = "simple"  # "simple" | "empotrada" | "voladizo"
nel = 4    #40        # número de elementos (par, para tener nodo central)
n_pasos = 10  #60     # número de incrementos de carga
tol = 1e-8         # tolerancia de convergencia (cambio relativo en EI)
max_iter = 200     # iteraciones máximas por paso
relax = 0.7        # factor de relajación de la rigidez secante (0 < relax <= 1)

# ----------------------------------------------------------------------------
# 2. Propiedades de la sección
# ----------------------------------------------------------------------------
A = b * h
I = b * h**3 / 12.0
EI = E * I
My = fy * b * h**2 / 6.0     # momento de primera plastificación
Mp = fy * b * h**2 / 4.0     # momento plástico
kappa_y = My / EI            # curvatura de fluencia


def curvatura(M):
    """Curvatura kappa(M) de la sección rectangular elástica-perfectamente plástica."""
    Ma = abs(M)
    if Ma <= My:
        k = Ma / EI
    else:
        Ma = min(Ma, 0.999999 * Mp)              # evita la singularidad en M = Mp
        k = kappa_y / np.sqrt(3.0 - 2.0 * Ma / My)
    return np.sign(M) * k


def rigidez_secante(M):
    """EI secante = M / kappa(M)."""
    if abs(M) <= My:
        return EI
    return abs(M) / abs(curvatura(M))


# ----------------------------------------------------------------------------
# 3. Malla, topología (Edof) y condiciones de contorno
# ----------------------------------------------------------------------------
nnod = nel + 1
ndof = 3 * nnod
x_nod = np.linspace(0.0, L, nnod)

# Dofs por nodo: [ux, uy, theta]  (numeración 1-based, como en CALFEM)
dofs = np.arange(1, ndof + 1).reshape(nnod, 3)
edof = np.array([np.hstack((dofs[i], dofs[i + 1])) for i in range(nel)])

ex = np.array([[x_nod[i], x_nod[i + 1]] for i in range(nel)])
ey = np.zeros((nel, 2))

n_c = nel // 2                      # nodo central
if apoyos == "simple":
    bc = np.array([dofs[0, 0], dofs[0, 1], dofs[-1, 1]])
    nodo_carga = n_c
    Pc_teo = 4.0 * Mp / L           # carga de colapso teórica (carga central)
elif apoyos == "empotrada":
    bc = np.hstack((dofs[0], dofs[-1]))
    nodo_carga = n_c
    Pc_teo = 8.0 * Mp / L
elif apoyos == "voladizo":
    bc = dofs[0].copy()
    nodo_carga = nnod - 1           # carga en el extremo libre
    Pc_teo = Mp / L
else:
    raise ValueError("apoyos debe ser 'simple', 'empotrada' o 'voladizo'")

dof_carga = dofs[nodo_carga, 1]     # dof vertical donde se aplica P (hacia abajo)


# ----------------------------------------------------------------------------
# 4. Funciones auxiliares de ensamblaje y post-proceso
# ----------------------------------------------------------------------------
def ensamblar(EI_el):
    """Matriz de rigidez global con EI secante por elemento."""
    K = np.zeros((ndof, ndof))
    for e in range(nel):
        ep = [E, A, EI_el[e] / E]              # [E, A, I_equivalente]
        Ke = cfc.beam2e(ex[e], ey[e], ep)
        K = cfc.assem(edof[e], K, Ke)
    return K


def momentos_elementos(a, EI_el):
    """Momentos en los extremos y en el centro de cada elemento."""
    M1 = np.zeros(nel)
    M2 = np.zeros(nel)
    for e in range(nel):
        ep = [E, A, EI_el[e] / E]
        Ke = np.asarray(cfc.beam2e(ex[e], ey[e], ep))
        ed = a[edof[e] - 1]
        fe = Ke @ ed                           # fuerzas nodales del elemento
        M1[e] = -fe[2]                         # momento interno en el nodo i
        M2[e] = fe[5]                          # momento interno en el nodo j
    return M1, M2, 0.5 * (M1 + M2)


def resolver(P, EI_el):
    """Resuelve el problema no lineal para la carga P (rigidez secante)."""
    f = np.zeros((ndof, 1))
    f[dof_carga - 1, 0] = -P
    convergio = False
    for it in range(max_iter):
        K = ensamblar(EI_el)
        a, r = cfc.solveq(K, f, bc)
        a = np.asarray(a).ravel()
        M1, M2, Mm = momentos_elementos(a, EI_el)
        EI_nuevo = np.array([rigidez_secante(m) for m in Mm])
        EI_nuevo = relax * EI_nuevo + (1.0 - relax) * EI_el
        cambio = np.max(np.abs(EI_nuevo - EI_el) / EI)
        EI_el = EI_nuevo
        if cambio < tol:
            convergio = True
            break
    return a, EI_el, M1, M2, Mm, convergio, it + 1


# ----------------------------------------------------------------------------
# 5. Análisis incremental
# ----------------------------------------------------------------------------
cargas = np.linspace(0.0, 0.995 * Pc_teo, n_pasos + 1)[1:]
EI_el = np.full(nel, EI)
P_hist, d_hist = [0.0], [0.0]
estado_final = None

print(f"My = {My/1e3:.2f} kN·m,  Mp = {Mp/1e3:.2f} kN·m")
print(f"Carga de colapso teórica Pc = {Pc_teo/1e3:.2f} kN  ({apoyos})")
print(f"{'paso':>4} {'P [kN]':>10} {'flecha [mm]':>12} {'iter':>5} {'Mmax/Mp':>8}")

for paso, P in enumerate(cargas, start=1):
    a, EI_el, M1, M2, Mm, ok, nit = resolver(P, EI_el.copy())
    if not ok:
        print(f"Paso {paso}: no converge (P = {P/1e3:.2f} kN). Cerca del colapso.")
        break
    delta = -a[dof_carga - 1]
    P_hist.append(P)
    d_hist.append(delta)
    Mmax = max(np.max(np.abs(M1)), np.max(np.abs(M2)))
    estado_final = (P, a.copy(), M1, M2, Mm, EI_el.copy())
    print(f"{paso:4d} {P/1e3:10.2f} {delta*1e3:12.3f} {nit:5d} {Mmax/Mp:8.3f}")

P_hist = np.array(P_hist)
d_hist = np.array(d_hist)

# ----------------------------------------------------------------------------
# 6. Comprobaciones con soluciones analíticas
# ----------------------------------------------------------------------------
if apoyos == "simple":
    k_el = 48.0 * EI / L**3                  # rigidez elástica (carga central)
    Py = 4.0 * My / L
elif apoyos == "empotrada":
    k_el = 192.0 * EI / L**3
    Py = 8.0 * My / L
else:
    k_el = 3.0 * EI / L**3
    Py = My / L

print(f"\nCarga de primera plastificación teórica Py = {Py/1e3:.2f} kN")
print(f"Flecha elástica en Py (teórica) = {Py/k_el*1e3:.3f} mm")
i_el = np.argmin(np.abs(P_hist - 0.5 * Py))
print(f"Rigidez elástica FEM / teórica = "
      f"{(P_hist[i_el]/d_hist[i_el])/k_el:.5f}  (debe ser ~1)")

# ----------------------------------------------------------------------------
# 7. Gráficas
# ----------------------------------------------------------------------------
P_f, a_f, M1_f, M2_f, Mm_f, EI_f = estado_final
uy = a_f[dofs[:, 1] - 1]
x_mid = 0.5 * (ex[:, 0] + ex[:, 1])
zona_plastica = np.abs(Mm_f) > My

fig, ax = plt.subplots(2, 2, figsize=(12, 8))

# Curva carga-flecha
ax[0, 0].plot(d_hist * 1e3, P_hist / 1e3, "o-", ms=3, label="CALFEM elastoplástico")
d_lin = np.linspace(0, Py / k_el, 10)
ax[0, 0].plot(d_lin * 1e3, k_el * d_lin / 1e3, "k--", label="Elástico (teórico)")
ax[0, 0].axhline(Pc_teo / 1e3, color="r", ls=":", label="Colapso teórico $P_c$")
ax[0, 0].axhline(Py / 1e3, color="g", ls=":", label="Primera fluencia $P_y$")
ax[0, 0].set_xlabel("Flecha bajo la carga [mm]")
ax[0, 0].set_ylabel("Carga P [kN]")
ax[0, 0].set_title("Curva carga–desplazamiento")
ax[0, 0].legend()
ax[0, 0].grid(True)

# Deformada
ax[0, 1].plot(x_nod, uy * 1e3, "b-")
ax[0, 1].set_xlabel("x [m]")
ax[0, 1].set_ylabel("Deflexión [mm]")
ax[0, 1].set_title(f"Deformada para P = {P_f/1e3:.1f} kN")
ax[0, 1].grid(True)

# Momento flector
x_M = np.ravel(ex)
M_plot = np.ravel(np.column_stack((M1_f, M2_f)))
ax[1, 0].plot(x_M, M_plot / 1e3, "b-", label="M(x)")
for s in (1, -1):
    ax[1, 0].axhline(s * My / 1e3, color="g", ls=":")
    ax[1, 0].axhline(s * Mp / 1e3, color="r", ls=":")
ax[1, 0].fill_between(x_mid, 0, 1, where=zona_plastica,
                      transform=ax[1, 0].get_xaxis_transform(),
                      color="orange", alpha=0.3, label="zona plastificada")
ax[1, 0].set_xlabel("x [m]")
ax[1, 0].set_ylabel("M [kN·m]")
ax[1, 0].set_title("Momento flector (verde: My, rojo: Mp)")
ax[1, 0].legend()
ax[1, 0].grid(True)

# Rigidez secante y curvatura
kap = np.array([curvatura(m) for m in Mm_f])
ax[1, 1].plot(x_mid, EI_f / EI, "m.-", label="EI_sec / EI")
ax2 = ax[1, 1].twinx()
ax2.plot(x_mid, kap / kappa_y, "c.-", label="kappa / kappa_y")
ax[1, 1].set_xlabel("x [m]")
ax[1, 1].set_ylabel("EI_sec / EI", color="m")
ax2.set_ylabel("kappa / kappa_y", color="c")
ax[1, 1].set_title("Degradación de rigidez y curvatura")
ax[1, 1].grid(True)

plt.tight_layout()
plt.show()
