"""
Análisis de Convergencia y Estabilidad Numérica (RK4 vs Leapfrog)
Capítulo 3.3 del TFG – Teoría de la Luna
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'mathtext.fontset': 'cm',
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 11,
    'grid.alpha': 0.3
})

# PROBLEMA FÍSICO (Kepler circular)
def aceleracion(r):
    r_norm = np.linalg.norm(r)
    return -r / r_norm**3

def paso_rk4(estado, h):
    def deriv(est): 
        r = est[0:2]; v = est[2:4]
        return np.concatenate((v, aceleracion(r)))
    k1 = deriv(estado)
    k2 = deriv(estado + 0.5*h*k1)
    k3 = deriv(estado + 0.5*h*k2)
    k4 = deriv(estado + h*k3)
    return estado + (h/6)*(k1 + 2*k2 + 2*k3 + k4)

def paso_leapfrog(r, v, h):
    v_med = v + 0.5*h*aceleracion(r)
    r_new = r + h*v_med
    v_new = v_med + 0.5*h*aceleracion(r_new)
    return r_new, v_new

def energia(r, v):
    return 0.5*np.dot(v, v) - 1.0/np.linalg.norm(r)

# Condiciones iniciales
r0 = np.array([1.0, 0.0])
v0 = np.array([0.0, 1.0])
estado0 = np.concatenate((r0, v0))
T = 2*np.pi


# 2. ANÁLISIS DE CONVERGENCIA 
N_pasos = np.array([20, 40, 80, 160, 320, 640, 1280, 2560])
h_vals = T / N_pasos

errores_rk4 = []
errores_lf = []

for N, h in zip(N_pasos, h_vals):
    # RK4
    estado = estado0.copy()
    for _ in range(N):
        estado = paso_rk4(estado, h)
    err_rk4 = np.linalg.norm(estado[0:2] - r0)
    
    # Leapfrog
    r, v = r0.copy(), v0.copy()
    for _ in range(N):
        r, v = paso_leapfrog(r, v, h)
    err_lf = np.linalg.norm(r - r0)
    
    errores_rk4.append(err_rk4)
    errores_lf.append(err_lf)

errores_rk4 = np.array(errores_rk4)
errores_lf = np.array(errores_lf)

# Cálculo numérico del orden
order_rk4 = np.polyfit(np.log10(h_vals), np.log10(errores_rk4), 1)[0]
order_lf  = np.polyfit(np.log10(h_vals), np.log10(errores_lf),  1)[0]

plt.figure(figsize=(9, 7))
plt.loglog(h_vals, errores_rk4, 'o-', color='red',  markersize=6, linewidth=2, label=f'RK4 (orden ≈ {order_rk4:.1f})')
plt.loglog(h_vals, errores_lf,  's-', color='blue', markersize=6, linewidth=2, label=f'Leapfrog (orden ≈ {order_lf:.1f})')

# Líneas de referencia teóricas
h_ref = np.array([h_vals[0], h_vals[-1]])
plt.loglog(h_ref, errores_rk4[0]*(h_ref/h_vals[0])**4, '--k', alpha=0.7, label=r'$\mathcal{O}(h^4)$')
plt.loglog(h_ref, errores_lf[0]*(h_ref/h_vals[0])**2,  ':k',  alpha=0.7, label=r'$\mathcal{O}(h^2)$')

plt.title('Análisis de convergencia del error global (escala log-log)')
plt.xlabel('Tamaño de paso $h$')
plt.ylabel('Error global en posición tras una órbita')
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()
plt.savefig('grafica_convergencia1.png', dpi=300)
plt.close()


# 3. ERROR DE ENERGÍA A LARGO PLAZO 
periodos = 2000
h = 0.005
N = int(2*np.pi * periodos / h)

r_rk4, v_rk4 = r0.copy(), v0.copy()
r_lf,  v_lf  = r0.copy(), v0.copy()

E0 = energia(r0, v0)
tiempos, deltaE_rk4, deltaE_lf = [], [], []

for i in range(N):
    # RK4
    estado = paso_rk4(np.concatenate((r_rk4, v_rk4)), h)
    r_rk4, v_rk4 = estado[0:2], estado[2:4]
    
    # Leapfrog
    r_lf, v_lf = paso_leapfrog(r_lf, v_lf, h)
    
    # Muestreamos cada 800 pasos
    if i % 800 == 0:
        t = i * h
        tiempos.append(t)
        deltaE_rk4.append(abs(energia(r_rk4, v_rk4) - E0))
        deltaE_lf.append(abs(energia(r_lf, v_lf) - E0))

plt.figure(figsize=(9, 6))
plt.semilogy(tiempos, deltaE_rk4, color='red',  linewidth=1.8, label='RK4')
plt.semilogy(tiempos, deltaE_lf,  color='blue', linewidth=1.0, label='Leapfrog')

# Referencia de error de máquina
plt.axhline(1e-16, color='gray', linestyle='--', linewidth=1, label='Error máquina ≈ $10^{-16}$')

plt.title('Error de energía a largo plazo (2000 periodos)')
plt.xlabel('Tiempo')
plt.ylabel(r'$|\Delta E|$')
plt.grid(True, which='both')
plt.legend(loc='upper left')
plt.tight_layout()
plt.savefig('grafica_convergencia2.png', dpi=300)
plt.close()
