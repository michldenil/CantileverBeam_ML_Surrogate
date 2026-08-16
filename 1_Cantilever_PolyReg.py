import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# Read Excel
# ==========================================
df = pd.read_excel("data/raw/Candilever_data.xlsx")

# ==========================================
# Input
# ==========================================
X = df[["Tk"]]

# Outputs
y_stress = df["Vx"]
y_disp = df["Dx"]

# ==========================================
# Polynomial Features
# ==========================================
degree = 3

poly = PolynomialFeatures(degree=degree)

X_poly = poly.fit_transform(X)

# ==========================================
# Stress Model
# ==========================================
stress_model = LinearRegression()
stress_model.fit(X_poly, y_stress)

stress_pred = stress_model.predict(X_poly)

stress_r2 = r2_score(y_stress, stress_pred)
stress_rmse = np.sqrt(mean_squared_error(y_stress, stress_pred))

# ==========================================
# Displacement Model
# ==========================================
disp_model = LinearRegression()
disp_model.fit(X_poly, y_disp)

disp_pred = disp_model.predict(X_poly)

disp_r2 = r2_score(y_disp, disp_pred)
disp_rmse = np.sqrt(mean_squared_error(y_disp, disp_pred))

# ==========================================
# Prediction
# ==========================================
new_thickness = 16.5

new_input = poly.transform([[new_thickness]])

predicted_stress = stress_model.predict(new_input)
predicted_disp = disp_model.predict(new_input)

# ==========================================
# Results
# ==========================================
print("="*55)
print(f"POLYNOMIAL REGRESSION (Degree = {degree})")
print("="*55)

print("\nStress")
print(f"R²    : {stress_r2:.4f}")
print(f"RMSE  : {stress_rmse:.2f}")

print("\nDisplacement")
print(f"R²    : {disp_r2:.4f}")
print(f"RMSE  : {disp_rmse:.2f}")

print("\nPrediction")
print(f"Thickness : {new_thickness} mm")
print(f"Stress    : {predicted_stress[0]:.2f}")
print(f"Disp.     : {predicted_disp[0]:.2f}")

# ==========================================
# Plot - Stress
# ==========================================
plt.figure(figsize=(10,6))

plt.scatter(X, y_stress, color="blue", label="ANSYS")
plt.plot(X, stress_pred, color="red", linewidth=2.5, label="Polynomial")

plt.title("Polynomial Regression - Stress")
plt.xlabel("Thickness (mm)")
plt.ylabel("Stress")
plt.grid(True)
plt.legend()

plt.show()

# ==========================================
# Plot - Displacement
# ==========================================
plt.figure(figsize=(10,6))

plt.scatter(X, y_disp, color="green", label="ANSYS")
plt.plot(X, disp_pred, color="orange", linewidth=2.5, label="Polynomial")

plt.title("Polynomial Regression - Displacement")
plt.xlabel("Thickness (mm)")
plt.ylabel("Displacement")
plt.grid(True)
plt.legend()

plt.show()