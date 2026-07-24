# -*- coding: utf-8 -*-
"""
TFG - Teoría de la Luna
Versión: Gráficas Independientes en Alta Resolución
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

# Configuración estética profesional
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 11,
    'axes.labelsize': 12,
    'legend.fontsize': 10
})

# --- Constantes y EOM ---
MU = 3.003e-6
XE = 1.0 - MU
RM = 0.002569

def Ueff(x, y):
    r1 = np.hypot(x + MU, y)
    r2 = np.hypot(x - 1.0 + MU, y)
    return 0.5 * (x**2 + y**2) + (1.0 - MU)/r1 + MU/r2

def cj_s(s): 
    return 2.0 * Ueff(s[0], s[1]) - s[2]**2 - s[3]**2

def eom(t, s):
    x, y, vx, vy = s
    r1 = np.hypot(x + MU, y); c1 = (1.0 - MU) / r1**3
    r2 = np.hypot(x - 1.0 + MU, y); c2 = MU / r2**3
    return [vx, vy, 2*vy + x - c1*(x + MU) - c2*(x - 1.0 + MU), -2*vx + y - (c1 + c2)*y]

def ic(x0, cjt):
    v2 = 2 * Ueff(x0, 0) - cjt
    return None if v2 <= 0 else np.array([x0, 0, 0, np.sqrt(v2)])

def poincare_fast(s0, t_max, n_cross=500):
    ev = lambda t, s: s[1]; ev.terminal = False; ev.direction = 1.0
    sol = solve_ivp(eom, (0, t_max), list(s0), method='DOP853', events=ev,
                    rtol=1e-10, atol=1e-12, dense_output=True, max_step=0.04)
    us, vus = [], []
    for te in sol.t_events[0][:n_cross]:
        sv = sol.sol(te)
        if sv[3] > 0: us.append(sv[0] - XE); vus.append(sv[2])
    return np.array(us), np.array(vus)


# --- Cálculos Base ---
xL1 = brentq(lambda x: x - (1-MU)/(x+MU)**2 + MU/(1-MU-x)**2, -MU + 1e-12, 1-MU-1e-12)
CJL1 = 2 * Ueff(xL1, 0)
vy0M = np.sqrt(MU/RM) - RM
sM = np.array([XE + RM, 0, 0, vy0M])


# ══════════════════════════════════════════════════════════════════
# FIGURAS 2, 3 y 4: SECCIONES DE POINCARÉ POR SEPARADO
# ══════════════════════════════════════════════════════════════════
CJ_vals = [cj_s(sM), cj_s(sM) - 0.4*(cj_s(sM) - CJL1), CJL1 + 5e-6]
tags = ['A', 'B', 'C']
titles = [r"Sección de Poincaré: $C_J = C_J^{\mathrm{Luna}}$", 
          r"Sección de Poincaré: $C_J$ Intermedio", 
          r"Sección de Poincaré: $C_J \approx C_J^{L1}$"]
cmaps = [plt.cm.Blues, plt.cm.Oranges, plt.cm.RdPu]

for i in range(3):
    print(f"Generando Poincaré Panel {tags[i]}...")
    plt.figure(figsize=(7, 6))
    cjt = CJ_vals[i]
    xs0 = list(np.linspace(XE + RM*0.5, XE + RM*1.5, 6))
    if tags[i] == 'C': xs0 += [xL1 - 0.001, xL1 + 0.0005]
    
    for k, x0 in enumerate(xs0):
        s0 = ic(x0, cjt)
        if s0 is not None:
            u, vu = poincare_fast(s0, 1500 * (2*np.pi/13.37))
            if len(u) > 3:
                plt.scatter(u*1e3, vu*1e3, s=0.6, color=cmaps[i](0.4 + 0.5*k/len(xs0)), rasterized=True)
    
    plt.title(titles[i])
    plt.xlabel(r"$x - x_{\oplus}$ ($10^{-3}$ u.c.)")
    plt.ylabel(r"$\dot{x}$ ($10^{-3}$ u.c./u.t.)")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'poincare_{tags[i]}.png', dpi=300)
    plt.close()
    print(f"✓ poincare_{tags[i]}.png guardada.")