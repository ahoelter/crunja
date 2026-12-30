# Throughput results

Time of the time loop on one device, measured on 2026-12-30. Each file holds one line of
JSON per grid size, precision and number of CPU cores.

| File | Hardware | Code |
|---|---|---|
| `h200.jsonl` | NVIDIA H200 | crunja |
| `a100.jsonl` | NVIDIA A100 80 GB | crunja |
| `cpu.jsonl` | 2 × AMD EPYC 9654, one core and all 192 cores | crunja |
| `cruna.jsonl` | 2 × AMD EPYC 9654, one core and all 192 cores | CRUNA |
| `implicit/cruna.jsonl` | 2 × AMD EPYC 9654, one core and all 192 cores | CRUNA, implicit derivative |

The case is a Gaussian pulse in a periodic cube of 1 m: linear acoustics, explicit central
derivative and filter of order 6, RK4, filter after every step, CFL number 0.5.

## crunja

Every line is one call of the timing script, which explains the entries of a line:

```bash
python benchmarks/gauss_pulse_timing.py --n 256 --steps 300 --precision single \
    --label "NVIDIA H200" --output results.jsonl
```

The run with 192 cores used one thread per core (`taskset`), the run with one core was
bound to it.

On the GPUs, JAX was allowed to use 95 % of the memory instead of the default 75 %, with
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`; without it the largest grids do not fit. The grids
grew until one no longer fitted; then the size halfway to the last one that fitted was
tried.

## CRUNA

CRUNA measures the time of every step itself. The lines were made from its output:

- `steps`: the steps counted; the first step of a run is left out.
- `seconds`: for each run, the sum of the times of these steps in s.
- `time_stepper_seconds`: the part of it for the time stepper in s. The rest is mainly the
  filter. CRUNA solves the tridiagonal system of the implicit filter also at
  `filter.alpha = 0`, where the filter is explicit.
- `processes`: MPI processes per direction, one per core.
- `derivative`: explicit as in crunja, or implicit (Lele, 1992), both of order 6. crunja
  has no implicit derivative yet, so the runs with it are kept apart and are not part of
  the figure.
- `build`: compiler, options and libraries.
- `commit`: the commit of the private copy of CRUNA it was built from. The files of the
  case are not part of that commit.

## Figure and table

The figure and the table in the README of the repository are made from these files:

```bash
python benchmarks/throughput_figure.py benchmarks/results/*.jsonl
```
