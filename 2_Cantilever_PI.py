import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# Read Excel
# ==========================================
df = pd.read_excel("data/raw/Candilever_data.xlsx")

# ==========================================
# Physics-based features
# ==========================================
df["Tk_inv2"] = 1 / df["Tk"]**2
df["Tk_inv3"] = 1 / df["Tk"]**3

# ==========================================
# Stress Model
# Stress ~ 1 / Thickness²
# ==========================================
X_stress = df[["Tk_inv2"]]
y_stress = df["Vx"]

stress_model = LinearRegression()
stress_model.fit(X_stress, y_stress)

stress_pred = stress_model.predict(X_stress)

stress_r2 = r2_score(y_stress, stress_pred)
stress_rmse = np.sqrt(mean_squared_error(y_stress, stress_pred))

# ==========================================
# Displacement Model
# Displacement ~ 1 / Thickness³
# ==========================================
X_disp = df[["Tk_inv3"]]
y_disp = df["Dx"]

disp_model = LinearRegression()
disp_model.fit(X_disp, y_disp)

disp_pred = disp_model.predict(X_disp)

disp_r2 = r2_score(y_disp, disp_pred)
disp_rmse = np.sqrt(mean_squared_error(y_disp, disp_pred))

# ==========================================
# Prediction at 11.5 mm
# ==========================================
new_thickness = 11.5

stress_input = [[1 / new_thickness**2]]
disp_input = [[1 / new_thickness**3]]

predicted_stress = stress_model.predict(stress_input)
predicted_disp = disp_model.predict(disp_input)

# ==========================================
# Results
# ==========================================
print("=" * 55)
print("PHYSICS-INFORMED REGRESSION")
print("=" * 55)

print("\nSTRESS MODEL")
print("Physics relationship: Stress ~ 1 / Thickness²")
print(f"R²   : {stress_r2:.4f}")
print(f"RMSE : {stress_rmse:.2f}")

print("\nDISPLACEMENT MODEL")
print("Physics relationship: Displacement ~ 1 / Thickness³")
print(f"R²   : {disp_r2:.4f}")
print(f"RMSE : {disp_rmse:.2f}")

print("\nPREDICTION")
print(f"Thickness          : {new_thickness} mm")
print(f"Predicted Stress   : {predicted_stress[0]:.2f}")
print(f"Predicted Disp.    : {predicted_disp[0]:.2f}")

print("=" * 55)