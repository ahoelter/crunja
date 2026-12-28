# References

The methods crunja implements, with their sources and the file of
[CRUNA](https://github.com/cruna-toolkit/public), below its folder `src`, that holds the
same method. The page of
each module names the equations or tables it uses and says where the two codes differ.

## Equations

| Block | Method | Source | CRUNA |
|---|---|---|---|
| `linear_acoustic_p_u` | linear acoustic equations for pressure and velocity | {cite:t}`hoelter2024` | `equations/linear_acoustic_p_u.f90` |

## Derivatives

| Block | Method | Source | CRUNA |
|---|---|---|---|
| `explicit_central_o2` | explicit central differences of order 2 | {cite:t}`lele1992,hoelter2024` | `diff/diff_x*_core_o2_e_c_p.f90` |
| `explicit_central_o4` | the same of order 4 | {cite:t}`lele1992,hoelter2024` | `diff/diff_pen_core_o4_e_c_p.f90` |
| `explicit_central_o6` | the same of order 6 | {cite:t}`lele1992,hoelter2024` | `diff/diff_pen_core_o6_e_c_p.f90` |

## Filters

| Block | Method | Source | CRUNA |
|---|---|---|---|
| `explicit_central_o2` to `explicit_central_o10` | Padé-type filters of order 2, 4, 6, 8 and 10 at `alpha = 0` | {cite:t}`gaitonde2000` | `filter/filter_pen_core_o*_i_c_o.f90` |

## Time steppers

| Block | Method | Source | CRUNA |
|---|---|---|---|
| `rk4` | classical fourth-order Runge-Kutta scheme | textbook scheme | `time/rk_o4_e.f90` |

## Initial conditions

| Block | Method | Source | CRUNA |
|---|---|---|---|
| `gauss_pulse` | Gaussian pressure pulse | {cite:t}`sakamoto2007` | case `acoustic_gauss_pulse` |

## Bibliography

````{container} bibliography
```{bibliography}
:all:
```
````
