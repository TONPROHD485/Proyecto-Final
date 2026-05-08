import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import durbin_watson
import statsmodels.stats.api as sms

# PASO 9: PREDICCIONES
# 1. Retomar tu dataset limpio y cargarlo en Python
df = pd.read_csv(r'C:\Users\tproh\OneDrive\Documentos\Ciencia de datos\Proyecto Final\spotify_3059940.csv') # La ubicacion de tu archivo csv p.e.j: 'C:\Users\tu_usuario\OneDrive\Documentos\Ciencia de datos\Proyecto Final\spotify_3059940.csv'

# Convertir TRUE/FALSE a 1/0
df["shuffle"] = df["shuffle"].map({True: 1, False: 0, "TRUE": 1, "FALSE": 0})
df["skipped"] = df["skipped"].map({True: 1, False: 0, "TRUE": 1, "FALSE": 0})

# 2. Definir variables X y Y
X = df[['shuffle', 'skipped']].astype(float)
Y = df['ms_played'].astype(float)

# Añadir la constante (intercepto)
X = sm.add_constant(X)

# 3. Entrenar el modelo
modelo = sm.OLS(Y, X).fit()

# Predicciones específicas solicitadas en el PDF (Paso 9)
print("--- Predicciones Específicas (Captura 3) ---")
# Caso 1: shuffle=1, skipped=0
pred_1 = modelo.predict([1, 1, 0]) 
print(f"1. shuffle=1, skipped=0 -> ms_played predicho: {pred_1[0]:.2f}")

# Caso 2: shuffle=0, skipped=1
pred_2 = modelo.predict([1, 0, 1])
print(f"2. shuffle=0, skipped=1 -> ms_played predicho: {pred_2[0]:.2f}")

# Caso 3: shuffle=0, skipped=0
pred_3 = modelo.predict([1, 0, 0])
print(f"3. shuffle=0, skipped=0 -> ms_played predicho: {pred_3[0]:.2f}")

# --- Cálculo de errores para Preguntas 2 a 5 del Paso 9 ---
df['predicciones_totales'] = modelo.predict(X)
df['error_absoluto'] = abs(df['ms_played'] - df['predicciones_totales'])

print("\n--- DATOS PARA RESPUESTAS PASO 9 ---")
print(f"Pregunta 2 (Total valores y^): {len(df)}")
print(f"Pregunta 3 (Fallo más cercano a Y): {df['error_absoluto'].min():.2f} ms")
print(f"Pregunta 4 (Fallo más lejano a Y): {df['error_absoluto'].max():.2f} ms")

# Crear tabla de resultados
resultados = pd.DataFrame({
    "ms_played_real": df["ms_played"],
    "ms_played_pred": df["predicciones_totales"],
    "residual": df["ms_played"] - df["predicciones_totales"]
})

print("\nPrimeros 10 resultados:")
print(resultados.head(10))

# --- PASO 11: RESIDUALES ---
# Fórmula: Residual = Y real - Y predicha
df['residuales'] = df['ms_played'] - df['predicciones_totales']

print("\n--- PASO 11: RESIDUALES (Captura 5) ---")
print(f"Residual más pequeño (el más negativo): {df['residuales'].min():.2f}")
print(f"Residual más grande (el más positivo): {df['residuales'].max():.2f}")

# --- PASO 12: DESVIACIÓN ESTÁNDAR DE RESIDUALES ---
std_residuales = df['residuales'].std()
print("\n--- PASO 12: DESVIACIÓN ESTÁNDAR (Captura 6) ---")
print(f"Desviación estándar de los residuales: {std_residuales:.2f}")

# --- PASO 13: CORRELACIÓN DE PEARSON ---
# Generamos la matriz de correlación para nuestras 3 variables
matriz_correlacion = df[['shuffle', 'skipped', 'ms_played']].corr()

print("\n--- PASO 13: CORRELACIÓN DE PEARSON (Captura 7) ---")
print(matriz_correlacion)

# --- PASO 14 y 15: R2 y RMSE ---
r2 = modelo.rsquared
# Calculamos el Root Mean Squared Error (RMSE) a mano con los residuales
rmse = (df['residuales'] ** 2).mean() ** 0.5

print("\n--- PASO 14: R2 (Captura 8) ---")
print(f"Valor de R^2: {r2:.6f}")

print("\n--- PASO 15: RMSE (Captura 9) ---")
print(f"Valor de RMSE: {rmse:.2f}")

# --- PASOS 16 y 17: REPORTE OLS ---
print("\n--- PASOS 16 y 17: REPORTE OLS ---")
print(modelo.summary())

# --- PASO 18: GRÁFICA RESIDUOS VS PREDICHOS ---
# Solo calculamos los datos, no usamos plt.show() por instrucción del PDF (Paso 10)
# Esta gráfica se integrará después en el dashboard consolidado.
residuos = modelo.resid
predichos = modelo.predict(X)

# --- PASO 19: DURBIN-WATSON (CAPTURAR ESTO PARA TU WORD) ---
dw_value = durbin_watson(residuos)
print("\n--- PASO 19: DURBIN-WATSON (Captura 11) ---")
print(f"Valor de Durbin-Watson: {dw_value:.4f}")

if 1.5 <= dw_value <= 2.5:
    print("Resultado: El supuesto de INDEPENDENCIA SE CUMPLE.")
else:
    print("Resultado: El supuesto de INDEPENDENCIA FALLA.")

# --- PASO 20: BREUSCH-PAGAN (CAPTURAR ESTO PARA TU WORD) ---
# La función devuelve varios valores, el que nos importa es el segundo (p-value)
nombres = ['Lagrange multiplier statistic', 'p-value', 'f-value', 'f p-value']
test_bp = sms.het_breuschpagan(residuos, modelo.model.exog)
print("\n--- PASO 20: BREUSCH-PAGAN (Captura 12) ---")
print(f"P-value de Breusch-Pagan: {test_bp[1]:.4f}")

if test_bp[1] > 0.05:
    print("Resultado: Hay homocedasticidad. El supuesto SE CUMPLE.")
else:
    print("Resultado: Hay heterocedasticidad. El supuesto FALLA.")
    
# --- PASO 10, 18 y 21: DASHBOARD CON LAS 4 GRÁFICAS (VERSIÓN CLASE) ---
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Dashboard RLM | Spotify - ms_played ~ shuffle + skipped', fontsize=16)

# 1. Top-Left: Paso 18 - Residuos vs Predichos
axs[0, 0].scatter(predichos, residuos, alpha=0.3, color='royalblue', s=15)
axs[0, 0].axhline(y=0, color='red', linestyle='--')
axs[0, 0].set_title('Paso 18 - Residuos vs Predichos')
axs[0, 0].set_xlabel('Valores predichos (ms_played)')
axs[0, 0].set_ylabel('Residuos')

# 2. Top-Right: Paso 21 - QQ-plot de residuales
sm.qqplot(residuos, line='s', ax=axs[0, 1])
axs[0, 1].set_title('Paso 21 - QQ-plot de residuales')

# 3. Bottom-Left: Distribución de residuales (Histograma)
axs[1, 0].hist(residuos, bins=40, color='royalblue', edgecolor='white')
axs[1, 0].set_title('Distribución de residuales')
axs[1, 0].set_xlabel('Residuales')
axs[1, 0].set_ylabel('Frecuencia')

# 4. Bottom-Right: Real vs Predicho
axs[1, 1].scatter(df['ms_played'], predichos, alpha=0.3, color='mediumseagreen', s=15)
# Línea diagonal perfecta y=x (para ver qué tanto le atinó)
max_val = max(df['ms_played'].max(), predichos.max())
axs[1, 1].plot([0, max_val], [0, max_val], color='red', linestyle='--')
axs[1, 1].set_title('Real vs Predicho')
axs[1, 1].set_xlabel('ms_played real')
axs[1, 1].set_ylabel('ms_played predicho')

plt.tight_layout()
plt.savefig("dashboard_3059940.png")
print("\n--- DASHBOARD GENERADO Y GUARDADO ---")
print("Dashboard guardado como 'dashboard_3059940.png'")
plt.show()