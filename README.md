# Teoría de la Luna: Dinámica Hamiltoniana y Análisis Computacional 🌕

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Repositorio oficial del **Trabajo Fin de Grado en Matemáticas** (Universidad Complutense de Madrid).  
Contiene la implementación computacional, simulaciones de mecánica celeste y validación de modelos analíticos frente a observaciones astrométricas.

---

## 📌 Descripción del Proyecto

Este proyecto combina la formulación analítica de la dinámica hamiltoniana con métodos computacionales avanzados para el estudio del sistema **Tierra-Sol-Luna**. Se exploran desde los desarrollos perturbativos clásicos hasta la dinámica no lineal en el **Problema Circular Restringido de los Tres Cuerpos (PCR3C)**.

### 🚀 Aspectos Clave e Implementación

1. **Topología y Puntos de Equilibrio (PCR3C):**
   * Cálculo numérico de los 5 Puntos de Lagrange ($L_1$ a $L_5$) mediante búsqueda de raíces con el método de Brent (`scipy.optimize.brentq`).
   * Delimitación de las Regiones de Hill y Curvas de Velocidad Cero (ZVC) para la Constante de Jacobi de la Luna ($C_J^{\text{Luna}}$) y los puntos de equilibrio.

2. **Secciones de Poincaré y Dinámica No Lineal:**
   * Integración numérica de alta precisión mediante el método explicit Runge-Kutta de orden 8(5,3) (`DOP853`) con tolerancias estrictas ($\text{rtol}=10^{-10}, \text{atol}=10^{-12}$).
   * Detección de eventos de cruce de plano ($y = 0, \dot{y} > 0$) para mapear la transición del orden al caos al variar la Constante de Jacobi ($C_J$).

3. **Modelo Analítico de Perturbaciones Lunares:**
   * Evaluación de los términos de la longitud verdadera lunar $\psi$: Ecuación del Centro, Evección, Variación, Ecuación Anual y Desigualdad Paraláctica.

4. **Validación Numérica con Efemérides Reales de la NASA:**
   * Consulta de datos astrométricos reales mediante la API `skyfield` y el catálogo de efemérides **JPL DE440** (`de440s.bsp`).
   * Extracción de la longitud eclíptica media y cálculo del residuo entre el modelo analítico y la órbita real.

---

## 🛠️ Requisitos e Instalación

Para ejecutar los scripts es necesario contar con Python 3.8+ y las siguientes librerías:

```bash
pip install numpy scipy matplotlib skyfield
