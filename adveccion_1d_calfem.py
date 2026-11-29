# -*- coding: utf-8 -*-
"""
Ecuación de advección 1D con CALFEM para Python
===============================================
Probado para calfem-python 3.6.13 y Python 3.9.

Problema:
    ∂u/∂t + c·∂u/∂x = 0,        0 < x < L,  t > 0
    u(x, 0) = u0(x)                         (condición inicial)
    u(0, t) = g(t) = u0(-c·t)  si c > 0     (condición de entrada)
    (en la salida x = L no se impone nada: la información sale del dominio)

Solución exacta: u(x, t) = u0(x - c·t)   (el perfil se traslada sin deformarse)

Discretización espacial con elementos lineales:
    M·du/dt + K·u = 0
  - Galerkin estándar:   M = ∫ψi ψj dx,   K = c·∫ψi ψj' dx
  - SUPG (Petrov-Galerkin, función de prueba ψi + τ·c·ψi'):
        M_supg = M + τ·c·∫ψi' ψj dx
        K_supg = K + τ·c²·∫ψi' ψj' dx,     τ = h/(2|c|)
Integración en el tiempo: método θ (θ = 1/2 → Crank-Nicolson)
    (M + θΔt·K)·u^{n+1} = (M - (1-θ)Δt·K)·u^n
En cada paso, la condición de entrada se impone con cfc.solveq.

Requisitos:  pip install calfem-python numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import calfem.core as cfc

# ---------------------------------------------------------------------------
# 1. Datos del problema
# ---------------------------------------------------------------------------
L = 1.0           # longitud del dominio
c = 1.0           # velocidad de advección (puede ser negativa)
nel = 200         # número de elementos
courant = 0.5     # número de Courant  Cr = |c|·Δt/h
t_final = 0.6     # tiempo final
theta = 0.5       # 0.5 = Crank-Nicolson, 1.0 = Euler implícito

x0, ancho = 0.2, 0.05   # centro y ancho del perfil inicial


def u0(x, perfil):
    """Condición inicial: pulso gaussiano (suave) o pulso cuadrado (discontinuo)."""
    if perfil == "gauss":
        return np.exp(-((x - x0) / ancho) ** 2)
    elif perfil == "cuadrado":
        return np.where(np.abs(x - x0) <= 0.1, 1.0, 0.0)
    raise ValueError(perfil)


def u_exacta(x, t, perfil):
    return u0(x - c * t, perfil)


# ---------------------------------------------------------------------------
# 2. Malla y topología (1 grado de libertad por nodo)
# ---------------------------------------------------------------------------
nnod = nel + 1
x = np.linspace(0.0, L, nnod)
h = L / nel
Edof = np.array([[e + 1, e + 2] for e in range(nel)])   # base 1 (CALFEM)
Ex = np.array([[x[e], x[e + 1]] for e in range(nel)])

dt = courant * h / abs(c)
nt = int(round(t_final / dt))
dt = t_final / nt


# ---------------------------------------------------------------------------
# 3. Matrices de elemento (lineales, integradas exactamente)
# ---------------------------------------------------------------------------
def adv1_masa(ex):
    """∫ ψi ψj dx"""
    he = ex[1] - ex[0]
    return he / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])


def adv1_conv(ex, c):
    """c·∫ ψi ψj' dx   (no simétrica)"""
    return c / 2.0 * np.array([[-1.0, 1.0], [-1.0, 1.0]])


def adv1_supg(ex, c):
    """Términos SUPG: masa  τc∫ψi'ψj dx  y difusión artificial  τc²∫ψi'ψj' dx."""
    he = ex[1] - ex[0]
    tau = he / (2.0 * abs(c))
    Ms = tau * c / 2.0 * np.array([[-1.0, -1.0], [1.0, 1.0]])
    Ks = tau * c**2 / he * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return Ms, Ks


def ensamblar(metodo):
    M = np.zeros((nnod, nnod))
    K = np.zeros((nnod, nnod))
    for e in range(nel):
        Me = adv1_masa(Ex[e])
        Ke = adv1_conv(Ex[e], c)
        if metodo == "supg":
            Ms, Ks = adv1_supg(Ex[e], c)
            Me = Me + Ms
            Ke = Ke + Ks
        cfc.assem(Edof[e], M, Me)
        cfc.assem(Edof[e], K, Ke)
    return M, K


# Matriz de masa de Galerkin para medir el error en norma L2
M_L2, _ = ensamblar("galerkin")


def norma_L2(v):
    return np.sqrt(v @ M_L2 @ v)


# ---------------------------------------------------------------------------
# 4. Integración en el tiempo (método θ + solveq para la condición de entrada)
# ---------------------------------------------------------------------------
nodo_entrada = 1 if c > 0 else nnod      # base 1
bc = np.array([nodo_entrada])


def resolver(perfil, metodo, guardar_cada=None):
    M, K = ensamblar(metodo)
    A = M + theta * dt * K                 # matriz del lado izquierdo (constante)
    B = M - (1.0 - theta) * dt * K         # matriz del lado derecho

    u = u0(x, perfil)
    historia = [(0.0, u.copy())]
    for n in range(1, nt + 1):
        t = n * dt
        b = (B @ u).reshape(-1, 1)
        g = u_exacta(x[nodo_entrada - 1], t, perfil)       # valor de entrada
        a, _ = cfc.solveq(A, b, bc, np.array([g]))
        u = np.asarray(a).ravel()
        if guardar_cada and n % guardar_cada == 0:
            historia.append((t, u.copy()))
    return u, historia


# ---------------------------------------------------------------------------
# 5. Resultados
# ---------------------------------------------------------------------------
print(f"h = {h:.4f},  Δt = {dt:.5f},  Courant = {abs(c)*dt/h:.3f},  pasos = {nt}")
print(f"Método θ con θ = {theta}\n")
print(f"{'perfil':>9} {'método':>9} {'error L2':>10} {'máx u':>8} {'mín u':>8}")

resultados = {}
for perfil in ["gauss", "cuadrado"]:
    ue = u_exacta(x, t_final, perfil)
    for metodo in ["galerkin", "supg"]:
        u, _ = resolver(perfil, metodo)
        resultados[(perfil, metodo)] = u
        err = norma_L2(u - ue) / norma_L2(ue)
        print(f"{perfil:>9} {metodo:>9} {err:10.4f} {u.max():8.3f} {u.min():8.3f}")

# 5a. Comparación en t final: Galerkin vs SUPG vs exacta
xx = np.linspace(0, L, 1000)
fig1, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, perfil in zip(axs, ["gauss", "cuadrado"]):
    ax.plot(xx, u0(xx, perfil), color="gray", lw=0.8, ls=":", label="Inicial")
    ax.plot(xx, u_exacta(xx, t_final, perfil), "k-", lw=1.2, label="Exacta")
    ax.plot(x, resultados[(perfil, "galerkin")], lw=1, label="Galerkin")
    ax.plot(x, resultados[(perfil, "supg")], lw=1, label="SUPG")
    ax.set_title(f"Pulso {perfil}, t = {t_final}")
    ax.set_xlabel("x")
    ax.grid(alpha=0.3)
axs[0].set_ylabel("u(x, t)")
axs[0].legend(fontsize=8)
fig1.suptitle(f"Advección 1D: {nel} elementos, Courant = {courant}, θ = {theta}")
fig1.tight_layout()
fig1.savefig("adveccion_comparacion.png", dpi=150)

# 5b. Evolución temporal (pulso gaussiano, SUPG)
_, hist = resolver("gauss", "supg", guardar_cada=max(1, nt // 4))
fig2, ax = plt.subplots(figsize=(9, 4))
for t, u in hist:
    linea, = ax.plot(x, u, lw=1.2, label=f"t = {t:.2f}")
    ax.plot(xx, u_exacta(xx, t, "gauss"), "--", color=linea.get_color(), lw=0.8)
ax.set_xlabel("x")
ax.set_ylabel("u(x, t)")
ax.set_title("Transporte del pulso gaussiano (SUPG: línea continua, exacta: punteada)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig2.tight_layout()
fig2.savefig("adveccion_evolucion.png", dpi=150)

plt.show()
