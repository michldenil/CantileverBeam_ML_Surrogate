# CantileverBeam\_ML\_Surrogate

A ML Surrogate Model to predict vonMisses Stress \& Displacement of a Cantilever beam of rectangular cross section at specified thickness, in this case it is 11.5.



FEA conducted for thickness 5,6....20 mm



1\_Cantilever\_PolyReg

Polynomial regression of Degree 3 is used

R² for Stress = 0.9891, for Displacement = 0.9703



2\_Cantilever\_PI

Physics informed regression is used

R² for Stress = 0.9999, for Displacement = 1

