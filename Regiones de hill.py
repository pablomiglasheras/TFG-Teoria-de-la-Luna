"""
TEORÍA DE LA LUNA — Regiones de Hill y Curvas de Velocidad Cero
Abril 2026 Pablo de Miguel Lasheras
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import brentq

# CONSTANTES
MU = 3.003e-6 
N  = 1.0  

# Posiciones fijas de los primarios en el sistema sinódico
X_SOL    = -MU
X_TIERRA = 1.0 - MU

def potencial_efectivo(x, y, mu=MU, n=N):
    """U_eff(x, y) = n²/2 (x² + y²) + (1-μ)/r₁ + μ/r₂"""
    r1 = np.sqrt((x - X_SOL)**2 + y**2)
    r2 = np.sqrt((x - X_TIERRA)**2 + y**2)
    return 0.5 * n**2 * (x**2 + y**2) + (1.0 - mu)/r1 + mu/r2


def derivada_Ueff_x(x, mu=MU):
    """∂U_eff/∂x (evaluada en y = 0)"""
    x1, x2 = -mu, 1.0 - mu
    r1 = np.abs(x - x1)
    r2 = np.abs(x - x2)
    if r1 < 1e-14 or r2 < 1e-14:
        return np.nan
    return x - (1.0 - mu) * (x - x1) / r1**3 - mu * (x - x2) / r2**3


def calcular_puntos_lagrange(mu=MU):
    """Calcula los 5 puntos de Lagrange (L1 a L5)"""
    eps = 1e-10
    f = lambda x: derivada_Ueff_x(x, mu)
    L1 = (brentq(f, -mu + eps, 1.0 - mu - eps), 0.0)
    L2 = (brentq(f, 1.0 - mu + eps, 1.0 - mu + 2.0), 0.0)
    L3 = (brentq(f, -mu - 2.0, -mu - eps), 0.0)
    L4 = (0.5 - mu,  np.sqrt(3.0)/2.0)
    L5 = (0.5 - mu, -np.sqrt(3.0)/2.0)

    return {'L1': L1, 'L2': L2, 'L3': L3, 'L4': L4, 'L5': L5}


# GENERACIÓN DE LA FIGURA
def generar_figura_regiones_hill():
    """Genera la figura de Regiones de Hill y Curvas de Velocidad Cero"""
    lag = calcular_puntos_lagrange()
    # Constante de Jacobi de la Luna
    xs_luna = X_TIERRA + 0.00257
    ys_luna = 0.0
    CJ_luna = 2.0 * potencial_efectivo(xs_luna, ys_luna)
    # Mallas
    xg = np.linspace(-1.8, 1.8, 900)
    yg = np.linspace(-1.8, 1.8, 900)
    Xg, Yg = np.meshgrid(xg, yg)
    Ug = 2.0 * potencial_efectivo(Xg, Yg)
    r_hill = (MU / 3.0)**(1.0/3.0)
    dx = r_hill * 4.0
    xz = np.linspace(X_TIERRA - dx, X_TIERRA + dx, 700)
    yz = np.linspace(-dx, dx, 700)
    Xz, Yz = np.meshgrid(xz, yz)
    Uz = 2.0 * potencial_efectivo(Xz, Yz)

    #FIGURA
    fig, (ax1, ax2) = plt.subplots(1, 2,figsize=(13, 7))
    fig.suptitle(r'Regiones de Hill y Curvas de Velocidad Cero — Sistema Sol-Tierra-Luna' + '\n' +
        r'$\mu = 3.003\times10^{{-6}}$, $C_J^{{\rm Luna}} = {:.5f}$'.format(CJ_luna),fontsize=20, y=1.02)
  
    #Vista global
    ax1.contourf(Xg, Yg, Ug, levels=[Ug.min(), CJ_luna], colors=['lightgray'], alpha=0.65)# Región prohibida
    ax1.contour(Xg, Yg, Ug, levels=[CJ_luna], colors=['black'], linewidths=2.2)# ZVC Luna

    # Curvas en puntos de Lagrange
    CJ_L1 = 2.0 * potencial_efectivo(*lag['L1'])
    CJ_L2 = 2.0 * potencial_efectivo(*lag['L2'])
    CJ_L3 = 2.0 * potencial_efectivo(*lag['L3'])
    ax1.contour(Xg, Yg, Ug, levels=[CJ_L1], colors=['red'], linewidths=1.2, linestyles='--')
    ax1.contour(Xg, Yg, Ug, levels=[CJ_L2], colors=['blue'], linewidths=1.2, linestyles='--')
    ax1.contour(Xg, Yg, Ug, levels=[CJ_L3], colors=['green'], linewidths=1.0, linestyles='--')

    # Primarios
    ax1.plot(X_SOL, 0, 'o', color='darkorange', ms=14, markeredgecolor='black', markeredgewidth=0.7, label='Sol')
    ax1.plot(X_TIERRA, 0, 'o', color='royalblue', ms=8, markeredgecolor='black', markeredgewidth=0.5, label='Tierra')

    # Puntos de Lagrange
    for nombre, (xl, yl) in lag.items():
        ax1.plot(xl, yl, 'x', color='darkred', ms=9, mew=2.2)
        ax1.text(xl + 0.07, yl + (0.07 if yl >= 0 else -0.11), f'${nombre}$', fontsize=9, color='darkred', fontweight='bold')

    ax1.set_xlim(-1.8, 1.8)
    ax1.set_ylim(-1.8, 1.8)
    ax1.set_aspect('equal')
    ax1.set_xlabel(r'$x_s$ [u.c.]')
    ax1.set_ylabel(r'$y_s$ [u.c.]')
    ax1.set_title('Vista global del sistema')
    ax1.grid(True, alpha=0.18)

    #Zoom
    ax2.contourf(Xz, Yz, Uz, levels=[Uz.min(), CJ_luna], colors=['lightgray'], alpha=0.65)
    ax2.contour(Xz, Yz, Uz, levels=[CJ_luna], colors=['black'],linewidths=2.5)
    ax2.contour(Xz, Yz, Uz, levels=[CJ_L1], colors=['red'],linewidths=1.3, linestyles='--')
    ax2.contour(Xz, Yz, Uz, levels=[CJ_L2], colors=['blue'], linewidths=1.3, linestyles='--')
    ax2.plot(X_TIERRA, 0, 'o', color='royalblue', ms=9, markeredgecolor='black', label='Tierra')
    ax2.plot(xs_luna, ys_luna, '*', color='gold', ms=13, markeredgecolor='black', label='Luna (P.I.)')

    for nombre in ['L1', 'L2']:
        xl, yl = lag[nombre]
        ax2.plot(xl, yl, 'x', color='darkred', ms=11, mew=2.8)
        ax2.text(xl + (0.0003 if nombre == 'L2' else -0.0015), yl + dx*0.12, f'${nombre}$', fontsize=10, color='darkred', fontweight='bold')

    ax2.set_xlim(X_TIERRA - dx, X_TIERRA + dx)
    ax2.set_ylim(-dx, dx)
    ax2.set_aspect('equal')
    ax2.set_xlabel(r'$x_s$ [u.c.]')
    ax2.set_ylabel(r'$y_s$ [u.c.]')
    ax2.set_title('Zoom: Región de Hill de la Tierra\n')
    ax2.grid(True, alpha=0.18)

    # Leyenda
    handles = [
        Line2D([0], [0], color='black', lw=2.2, label='ZVC$_{\\rm Luna}$ actual'),
        Line2D([0], [0], color='lightgray', lw=8, alpha=0.65, label='Región prohibida'),
        Line2D([0], [0], color='red', lw=1.2, ls='--', label='$C_J = C_{L_1}$'),
        Line2D([0], [0], color='blue', lw=1.2, ls='--',label='$C_J = C_{L_2}$'),
        Line2D([0], [0], color='green',lw=1.0,  ls='--', label='$C_J = C_{L_3}$'),
    ]
    ax1.legend(handles=handles, loc='upper right', fontsize=9)
    plt.tight_layout()
    
    
if __name__ == "__main__":
    generar_figura_regiones_hill()