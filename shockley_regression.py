import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import pandas as pd

# 1. Datos experimentales extraídos directamente del reporte de Excel
# Voltaje en el diodo (V) medido con Puente LCR
voltaje_experimental = np.array([
    0.06364, 0.42838, 0.74280, 0.75872, 0.76614, 0.77338, 0.78366, 0.79072, 
    0.79641, 0.80241, 0.80639, 0.81014, 0.81156, 0.81362, 0.81521, 0.81744, 
    0.81904, 0.82136, 0.82337, 0.82603
])

# Corriente en el diodo (I) en Amperios medida con Multímetro
corriente_experimental = np.array([
    0.000, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 
    0.001, 0.001, 0.002, 0.002, 0.002, 0.003, 0.003, 0.003, 
    0.003, 0.004, 0.004, 0.005
])

# 2. Definición del modelo matemático (Ecuación de Shockley)
# V_T (Voltaje térmico) a temperatura ambiente aproximada (25°C) es ~25.85 mV
VT = 0.02585 

def modelo_shockley(V, Is, n):
    """
    Ecuación de Shockley: I = Is * (exp(V / (n * VT)) - 1)
    """
    return Is * (np.exp(V / (n * VT)) - 1)

# 3. Ajuste del modelo por Regresión No Lineal (curve_fit)
# p0 son las estimaciones iniciales [Is_inicial, n_inicial]
# bounds limita a valores físicamente lógicos (Is > 0, n >= 1)
estimaciones_iniciales = [1e-9, 1.5]
limites = ((0, 1.0), (1e-3, 5.0))

parametros_optimizados, covarianza = curve_fit(
    modelo_shockley, 
    voltaje_experimental, 
    corriente_experimental, 
    p0=estimaciones_iniciales,
    bounds=limites,
    maxfev=10000
)

Is_estimada, n_estimado = parametros_optimizados

print("="*50)
print("Resultados de la Regresión No Lineal")
print("="*50)
print(f"Corriente de saturación inversa (Is) estimada: {Is_estimada:.4e} A")
print(f"Factor de idealidad (n) estimado: {n_estimado:.4f}")
print("="*50)

# 4. Generación de puntos continuos para la curva del modelo ajustado
voltaje_modelo = np.linspace(min(voltaje_experimental), max(voltaje_experimental), 500)
corriente_modelo = modelo_shockley(voltaje_modelo, Is_estimada, n_estimado)

# 5. Graficación con Matplotlib
plt.figure(figsize=(9, 6))
plt.scatter(voltaje_experimental, corriente_experimental, color='red', label='Datos Experimentales (Excel)', zorder=5)
plt.plot(voltaje_modelo, corriente_modelo, color='blue', linestyle='-', linewidth=2, label=f'Modelo de Shockley Ajustado\n(Is={Is_estimada:.2e} A, n={n_estimado:.2f})')

# Personalización de la gráfica estilo reporte de laboratorio profesional
plt.title('Curva Característica I-V del Diodo Zener 1N4733\n(Regresión No Lineal)', fontsize=13, fontweight='bold')
plt.xlabel('Voltaje en el Diodo $V$ (V)', fontsize=11)
plt.ylabel('Corriente en el Diodo $I$ (A)', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=10, loc='upper left')

# Guardar la imagen automáticamente para que la insertes en tu Word
plt.savefig('shockley_regression_curve.png', dpi=300, bbox_inches='tight')
plt.show()