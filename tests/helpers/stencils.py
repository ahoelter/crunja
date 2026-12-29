"""Published stencils the tests compare against."""

# order -> (c_1, ..., c_w) of the explicit central first derivative
# df_i = Σ_k c_k (f_{i+k} - f_{i-k}) / dx; Hölter et al. (2024), eqs. (A1) to (A3)
CENTRAL_COEFFICIENTS = {
    2: (1 / 2,),
    4: (2 / 3, -1 / 12),
    6: (3 / 4, -3 / 20, 1 / 60),
}
