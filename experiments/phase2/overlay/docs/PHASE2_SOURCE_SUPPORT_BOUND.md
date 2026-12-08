# Optional source-support transport bound

The explicit reference path uses the complete dictionary source grid:
`source_probability_tolerance=None`. After independent review, the production
default selects `source_probability_tolerance=1e-12`. The complete source implementation was
saved separately before this optional approximation was added. A nonzero
tolerance changes the scientific configuration fingerprint and requires its
own calibration record.

The optional value `epsilon=1e-12` concerns the **expected observed-vector L1
transport error per incoming photon**, for fixed amplitudes and detector
parameters, in exact arithmetic. It is not a floating-point theorem, an error
bound for two independently optimised parameter estimates, a false-positive
rate, a simultaneous confidence statement, or a concentration guarantee.

## Reference operators and allowed parameters

The finite-grid reference applies sampled Gaussian broadening, geometric
low-energy tail, Si escape and a single fused affine/CDF observation map.
Gaussian kernels are normalised over their complete offset support, including
off-grid destinations, before masking out-of-grid photons. Surviving
destinations are never renormalised.

The core fixes the following physical ranges:

- offset in `[-0.05,0.05]` keV and gain in `[-0.01,0.01]`;
- `a,b >= 0`, `a+6.4*b <= 0.06**2`;
- escape shift 1.740 keV, with escape fraction in `[0,0.05]`;
- low-tail fraction at most `fmax=0.1`, and scale at most `tau_max=0.06` keV;
- Gaussian support at least eight source standard deviations.

These assumptions are part of the code and recorded support metadata. The
bound does not apply outside them.

## Source support

Let `d` be the native source-bin width and `[L,H]` the union of observed-bin
**edges**. Compute

```
xmin = min((L-offset)/(1+gain))
xmax = max((H-offset)/(1+gain))
```

over all four offset/gain endpoint combinations. Corners are used even if an
edge is negative. Let

```
sigma_max = 0.06*sqrt(max(1,max(source_E)/6.4))
R = ceil(8*sigma_max/d)
G = R*d
epsilon_tail = epsilon/4
T = tau_max*log(fmax/epsilon_tail)
```

Keep source bins covering the edge interval

```
[xmin-G-2*d, xmax+1.740+G+T+2*d]
```

and clamp only to the original native source extent. The two-bin margin
conservatively covers bin-edge versus centre conventions and escape rebin
overlap. Full-native source templates are normalised **before** this slice;
their cropped areas are not restored to one. Zero-response observability and
the 5% area screen are computed on the complete original source grid.

## Discarded-source and leave-and-return paths

The geometric tail has `q=exp(-d/tau)` and mass at integer shift `j` equal to
`(1-q)*q**j`, for `j>=0`. The mass at shifts at least `m` is exactly `q**m`.
Including its mixture fraction, a required downward shift of at least `T`
therefore has probability at most

```
fmax*exp(-T/tau_max) = epsilon_tail.
```

Two source-transport error classes are bounded separately:

1. A photon initially above the retained source interval must still travel
   down at least `T` after the largest downward Gaussian shift and optional
   Si escape before it can contribute to the observed window. Its observed
   mass is at most `epsilon_tail`.
2. A photon initially retained can first leave the retained upper boundary
   during Gaussian broadening, then return by its low-energy tail. Once it
   has crossed that boundary, reaching the inverse observed window after
   escape again requires a tail shift of at least `T`. This omitted path also
   has mass at most `epsilon_tail`.

The two bounds sum conservatively to `2*epsilon_tail` per source photon. A
tighter source-inside/source-outside partition is possible but not used.
Photons initially below the retained lower boundary cannot reach the inverse
observed window even after the largest upward Gaussian shift. Tail and escape
move only towards lower source-bin indices. Paths leaving the retained lower
boundary at any intermediate stage cannot return to the observed window.
This new-boundary argument is needed only when the retained lower index is
greater than zero. If it is clamped to zero, the full and bounded computations
share the original native lower boundary and introduce no additional lower
exit paths. Likewise, an upper bound clamped to the original source end adds
neither discarded high-source photons nor a new upper exit boundary.

The argument includes paths that leave the cropped computational grid and
would subsequently return in the full reference; it does not merely bound
the area of initially discarded source templates.

## Gaussian support-normalisation change

After upper cropping, the implementation can use a smaller Gaussian support
radius. For every retained source bin, both radii remain at least eight times
that bin's standard deviation. Put `s=sigma/d`, and let `r>=8*s`. The omitted
unnormalised discrete-Gaussian tails obey the monotone sum/integral bound

```
2*sum(exp(-k*k/(2*s*s)), k=r+1..infinity)
    <= sqrt(2*pi)*s*erfc(r/(sqrt(2)*s)).
```

The complete discrete normalising denominator is at least its central term,
one. The L1 distance between the two normalised kernels is twice their
tail-probability difference. A uniform conservative bound is consequently

```
delta_G = 2*sqrt(2*pi)*smax_full*erfc(8/sqrt(2)),
smax_full = sigma_max/d.
```

All subsequent response maps are nonnegative substochastic operators, so they
cannot increase this L1 error. On the 4096-bin, 0.01-keV native grid,
`delta_G` is about `9.36e-14`. If `delta_G > epsilon/2` and cropping is needed,
the helper refuses the requested approximation and requires the full-grid
option; it does not silently weaken the tolerance.

The final bound is

```
||mean_full - mean_bounded||_1
    <= (2*epsilon_tail + delta_G) * total_input_counts
    <= epsilon * total_input_counts.
```

For `epsilon=1e-12` on the original native grid, the displayed conservative
coefficient is about `5.94e-13`. If no source bins are cropped, the support
approximation contribution is zero.

## Numerical evidence and metadata

Float64 CDF interpolation, filtering and summation introduce rounding error;
that error is not covered by the exact-arithmetic transport bound. Numerical
tests separately compare full and bounded operators at physical bounds,
around both cropped boundaries and on independently drawn mixtures. Their
observed numerical differences and tolerances are evidence, not a proof of a
universal floating-point error limit.

Metadata records the full and retained source grids, inverse edge interval,
Gaussian and tail padding, error budgets and per-atom omitted **source** mass.
That source mass may be substantial; it is not the probability of reaching
the observation window. A per-fit count bound evaluates the transport bound
at the reported amplitudes. Ill-conditioning and local optimisation can
still make separately optimised full and bounded fits differ; fit equality is
not asserted.
