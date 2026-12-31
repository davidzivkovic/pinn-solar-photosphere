# stellar-spectra-1d-lte

1D LTE stellar continua computed with **Adora** using **MARCS** model
atmospheres (one atmosphere = one "pixel", looped model by model). The goal is
to replicate the model continuum plot (`log F_nu` vs. wavelength) from David F.
Gray's *The Observation and Analysis of Stellar Photospheres* and check it
against Planck blackbody curves.

## What it's doing

An atmosphere model gives temperature, pressure, electron density, and mass
density as a function of depth. `marcs_loader.py` reads a 1D MARCS model file,
converts it from CGS to SI, flips the depth order so the deep boundary is at
index `0`, and packs it into the `(1, 1, Nz)` cube that Adora expects.

**Adora** ([Adora repository](<link-to-adora-repo>)) is a separate 1D LTE
radiative transfer and spectral synthesis code built on JAX and Lightweaver
(not included here). Given an atmosphere cube and layer thicknesses `dz`, it
computes the emergent Stokes intensity across a wavelength grid. It doesn't
have a viewing-angle `mu` argument, so plane-parallel rays at different angles
are handled by scaling the layer thickness `dz -> dz / mu`, and emergent flux
is integrated with Gauss–Legendre quadrature:

```
F_nu = 2 * pi * integral_0^1 I_nu(mu) * mu * dmu
```

The line list used (`kurucz_6301_6302.linelist`, read from `ADORA_REPO`) only
contains two Fe I lines around 6301–6303 Å, so the result from 3000 to 10500 Å
is effectively pure continuum. Extra wavelength points are placed `±2 Å` around
the Balmer (3646 Å) and Paschen (8204 Å) edges so the jumps stay sharp.

<img src="./gray_continua.png" alt="MARCS model continua" width="750">

*Figure 1: Model stellar continua computed with Adora from different MARCS
atmospheres. Solid lines correspond to log g = 4.5, dashed lines to log g = 2.5,
and dotted lines show the Planck blackbody flux (π Bν(Teff)) for comparison.*

## Files

```
marcs_loader.py    parses MARCS .mod / .mod.gz files into Adora SI cubes
continua_plot.py   loops over models, integrates F_nu, caches and plots
models_grid/       selected MARCS atmosphere models
results/           output folder for figures
gray_continua.png  current continuum plot
requirements.txt   numpy, matplotlib, jax, lightweaver
```

One detail worth noting in `marcs_loader.py`: `nH` is computed from the
model's mass density `rho` and abundance-weighted mean atomic mass `mu_nuc`
rather than `Pg / (kT) - ne`, because in cool stars (e.g. `Teff = 4000 K`) a
few percent of hydrogen is already bound in `H2` molecules.

## Running it

You need a working Adora checkout (not included) and a Python environment
where Adora imports work (`numpy`, `matplotlib`, `jax`, `lightweaver`).

```bash
export ADORA_REPO=~/Adora_exp

# Compute continua for all matching models in models_grid/ and save the plot
python continua_plot.py --marcs-dir models_grid --recompute

# Compute only specific surface gravities
python continua_plot.py --marcs-dir models_grid --recompute --logg 4.5 2.5

# Replot from the cached continua.npz without recomputing
python continua_plot.py
```

`continua_plot.py` prints `log F(5000)`, `log F(8000)`, `F / (pi * B_nu)` at
5000 Å, and the Balmer jump ratio `F(3648) / F(3644)` for each model as a
sanity check.

## Models & naming convention

Models come from **MARCS** (*Model Atmospheres with a Radiative and
Convective Scheme*, Gustafsson et al. 2008), a grid of 1D hydrostatic LTE
atmospheres for F, G, K, and M stars:
[marcs.astro.uu.se](https://marcs.astro.uu.se/) (also mirrored at
[marcs.oreme.org](https://marcs.oreme.org/)).

`models_grid/` holds a small selection of standard-composition models with
`[Fe/H] = 0`, `[alpha/Fe] = 0`, and microturbulence `2 km/s` — plane-parallel
(`p`) for `log g >= 3` and spherical (`s`, `1 Msun`) below.

MARCS encodes the model parameters directly in the filename. Taking
`p2500_g+3.0_m0.0_t00_st_z-0.25_a+0.10_c+0.00_n+0.00_o+0.10_r+0.00_s+0.00` as
an example:

```
p       geometry: p = plane-parallel, s = spherical
2500    effective temperature Teff [K]
g+3.0   log g (surface gravity, g in cm/s^2)
m0.0    mass in solar masses (0.0 for plane-parallel models)
t00     microturbulence parameter xi [km/s] (e.g. t02 = 2 km/s)
st      composition class: st = standard (others: ap, ae, cn, etc.)
z-0.25  metallicity [Fe/H]
a+0.10  alpha-element enhancement [alpha/Fe]
c+0.00  [C/Fe]
n+0.00  [N/Fe]
o+0.10  [O/Fe]
r+0.00  r-process element ratio [r/Fe]
s+0.00  s-process element ratio [s/Fe]
```

## Limitations

- Spherical MARCS models are flattened to 1D plane-parallel geometry when passed
  to Adora.
- Viewing-angle integration uses `dz / mu` scaling (exact for plane-parallel
  geometry only).
- Only two Fe I lines are in the line list, so the output is effectively pure
  continuum (no line blanketing).
- The MARCS grid ends at `8000 K`; hotter stars require another grid such as
  ATLAS9.

## References

- Gustafsson, B., Edvardsson, B., Eriksson, K., Jørgensen, U. G., Nordlund, Å.,
  & Plez, B. 2008, *Astronomy & Astrophysics*, 486, 951
- Gray, D. F., *The Observation and Analysis of Stellar Photospheres*
