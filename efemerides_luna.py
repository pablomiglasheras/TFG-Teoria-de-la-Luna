# -*- coding: utf-8 -*-
"""
Created on Sat Jun  6 13:22:41 2026

@author: pablo
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros orbitales
PARAMETRO_M = 0.0748
E_LUNAR     = 0.0549
E_SOLAR     = 0.0167
AMPLITUD_PARAL_SEG = 125.0

# Tiempo en revoluciones sinódicas (0 a 2)
t_rev     = np.linspace(0, 2, 3600)
t_grados  = t_rev * 360

l_t_grados   = t_grados
D_t_grados   = t_grados
l_p_t_grados = t_grados / 13.37

# Términos en segundos de arco
ec_centro_t_seg  = np.degrees(2 * E_LUNAR * np.sin(np.radians(l_t_grados))) * 3600
eveccion_t_seg   = np.degrees((15/4) * PARAMETRO_M * E_LUNAR * np.sin(np.radians(2*D_t_grados - l_t_grados))) * 3600
variacion_t_seg  = np.degrees((11/8) * PARAMETRO_M**2 * np.sin(np.radians(2*D_t_grados))) * 3600
ec_anual_t_seg   = np.degrees(-3 * PARAMETRO_M * E_SOLAR * np.sin(np.radians(l_p_t_grados))) * 3600
d_paral_t_seg    = AMPLITUD_PARAL_SEG * np.sin(np.radians(D_t_grados))

# Figura
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(t_rev, ec_centro_t_seg, color='blue',    linewidth=1.8, label='Ec. del Centro')
ax.plot(t_rev, eveccion_t_seg,  color='red',     linewidth=1.8, label='Eveccion')
ax.plot(t_rev, variacion_t_seg, color='green',   linewidth=1.8, label='Variacion')
ax.plot(t_rev, ec_anual_t_seg,  color='magenta', linewidth=1.8, label='Ec. Anual')
ax.plot(t_rev, d_paral_t_seg,   color='yellow',  linewidth=1.8, label='Des. Paralactica')

ax.set_xlabel('Tiempo (rev. sinodicas)')
ax.set_ylabel('Perturbacion (segundos)')
ax.set_title(r'Terminos de la longitud verdadera $\psi$ (ec. 2.62)')
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=9)
ax.grid(True, which='both')
ax.minorticks_on()

plt.tight_layout()
plt.savefig('terminoslongitud_verdadera.jpg', bbox_inches='tight')
plt.show()