# Quantum electron spectroscopy

Use `EELS` for a single spectrum of intensity versus energy loss. Use `MomentumEELS`
to see how that spectrum varies with momentum. Both use the same measurements.
This development module uses small, open, half-filled chains. Install this checkout
with `pip install -e '.[viz]'` to run `notebooks/14_quantum_eels.ipynb`.

`quscope.eels` holds the chain workflow: `EELS`, `MomentumEELS`, `HubbardChain`,
the result classes, the projection helpers and the `lehmann` reference. The
exploratory tools described from "Small spectral circuits and hBN" onward are in
`quscope.eels.experimental`. Their names and signatures may change between releases.

## A single EELS spectrum

```python
from quscope.eels import EELS, HubbardChain

model = HubbardChain(sites=4, hopping=1, inter_hopping=0.6, U=2, spacing_angstrom=2.5)
spectrum = EELS(model, energy_resolution=1.0).run()
energy, intensity = spectrum.energy_ev, spectrum.intensity
spectrum.plot()
```

The default gives a uniform average over the chain's full momentum range,
0 ≤ qa ≤ π. Only the on-site terms survive this average, so QuScope computes
the trace of the site response divided by the site count. You need no momentum
grid. The shaded band shows one sampling standard error at each energy. The
energies share shots. With `algorithm="exact"`, the deterministic curve has
no sampling band.

### Collect over a circular aperture

For a parallel beam, supply the collection semi-angle in milliradians and
accelerating voltage in volts. Set the model's physical site spacing in Å.

```python
aperture = EELS(model, collection_mrad=3, voltage=200e3).run()
aperture.plot()
```

This averages the signed charge response uniformly over a centered disk in
transverse momentum. QuScope integrates each site's phase difference analytically
using the [normalized disk transform](https://physics.byu.edu/faculty/colton/docs/phy471-winter08/notes-days-34-and-35.pdf#page=15).
The model treats the chain as lying in the transverse plane. It omits Coulomb
weighting, longitudinal transfer, elastic background and detector calibration.
Intensity is a relative response in inverse eV. Changing the aperture changes
the average, without scaling by the number of electrons collected.

To compare apertures or inspect momentum dependence **without another run**, use
the stored response. The uncertainty includes the covariance of shared shots.

```python
result = spectrum.response
ax = spectrum.plot()
result.spectrum(collection_mrad=3, voltage=200e3).plot(ax=ax)
result.plot_dispersion()
```

## Momentum-resolved EELS

```python
import numpy as np
from quscope import get_backend
from quscope.eels import HubbardChain, MomentumEELS

model = HubbardChain(sites=4, hopping=1, inter_hopping=0.6, U=2, V=0,
                     spacing_angstrom=2.5)
experiment = MomentumEELS(model, algorithm="local_kick", energy_resolution=1,
                          dt_fs=0.25, backend=get_backend("simulator", seed=17))
print(experiment.resource_summary())  # no backend connection
result = experiment.run(momentum_points=31, energy_ev=np.linspace(0, 5.5, 111))
parallel, opposite, charge, magnetization = result.spectra
print(result.spatial_areas((2, 5.5)).standard_errors)
print(experiment.preparation_diagnostic((2, 5.5)))
```

The open chain has hopping terms −t(c†ᵢcᵢ₊₁ + h.c.) for each spin, on-site
repulsion U n↑ n↓ and nearest-neighbor coupling V nᵢ nᵢ₊₁. Energies are in eV.
The first bond uses `hopping`. Every other bond uses `inter_hopping`, which
defaults to the same value. The sector has equal up and down populations.
Choosing nonzero V gives the extended Hubbard model with the unshifted density
interaction, including at the ends.

### What the measurements contain

1. Prepare a product of isolated two-site ground states. This is generally
   nonstationary under the connected Hamiltonian.
2. At source j apply exp(∓iπ n/2) to wire 2j. The wire pairs alternate between
   (up, down) and (down, up). A second-order product formula uses fermionic swaps
   to bring each hopping pair together. The nearest-neighbor V gates can require
   additional hardware routing.
3. Measure every occupation. Read binary strings with wire zero at the right.
   Half the difference between kick signs estimates each spin contribution,
   assuming spin inversion. Their sum is charge and their difference corresponds
   to longitudinal magnetization n↑ − n↓. Charge EELS alone cannot separate them.
4. By default, reflect the measured left half of the chain and reject shots outside
   the sector. Set `reflect=False` to measure all sources and `postselect=False`
   to retain other sectors. Reflection assumes a symmetric specimen, preparation
   and dynamics. Finite Trotter steps and device errors can break these symmetries.

`result.signal` has axes (relative spin, detector site, source site, time).
`result.site_response` sums the filtered spin contributions over the spin axis.
`result.spectra` has shape (4, momentum, energy). Momentum is dimensionless
qa and `result.q_rad_angstrom` gives q in radians per Å. The real projection
weights each pair by cos(qa(i−j))/L for L sites. No negative estimates are clipped.

Use `result.at_momenta(qa)` to change the path without executing more circuits.
`experiment.replay(result.records, momentum_points=51)` starts from counts keyed
by (site, sign, time index). Use the same model, wire convention, time grid and
source coverage when importing archived data. The notebook includes an optional
loader for the original simulator and Marrakesh archives. It excludes calibration
circuits. The archive files remain external.

### A test for missing correlations

At qa = π/2 the normalized patterns (−1, 1, 1, −1)/2 and (−1, −1, 1, 1)/2
probe inner versus outer sites and right versus left dimers. The mean of their
responses equals the response at **this momentum**. The table uses exact
propagation, the same time filter as the circuits and a 2–5.5 eV window.

| Initial state | Even area | Odd area | Mean |
|---|---:|---:|---:|
| Connected ground state | 0.53861 | 0.04297 | 0.29079 |
| Isolated dimers | 0.54444 | 0.00000 | 0.27222 |

The mean falls 6.39%. Each prepared dimer has exactly two particles, so the
population difference annihilates the initial state. The connected ground state
allows charge fluctuations between dimers. `preparation_diagnostic` reports the
two areas and flags a vanishing mode with an absolute tolerance of 1e−12.
It compares deterministic controls. A small sampled signal needs an uncertainty
estimate before interpretation.

With one Trotter step per interval, the dimer product gives an odd area of
0.00252 when reflecting the two left sources. Using all four sources gives
numerical zero. The two spin hopping layers have different roles in a finite
step. Reflection of a source at wire 2j can therefore change the bias. The
noiseless controls respect the experiment's `reflect` setting. Both choices
agree under exact evolution.

`result.spatial_areas(window, weights)` accepts one pattern per row and uses the
real part of w† S w. `result.momentum_areas(window)` gives the corresponding
momentum integrals. Both integrate the sine kernel before propagating covariance,
including correlations across detectors, spins, reflected columns and projections.
The standard errors assume independent shots across settings. They exclude
preparation error, Trotter bias, readout drift and calibration uncertainty.

## Resolution, cost and execution

For a stationary, spin-symmetric ground state, the sine transform measures the
Gaussian-broadened difference S(q,E) − S(q,−E). A nonstationary preparation gives
a signed response without a general positivity guarantee. `energy_resolution`
is the Gaussian full width at half maximum (FWHM). With σ = FWHM / √(8 ln 2),
the time envelope is exp[−(σt/ℏ)²/2]. Sampling stops at the first grid point where
the envelope reaches `cutoff` (default 0.01) or below. The default grid uses
111 loss points up to 5.5 eV, capped at 95% of πℏ/Δt. Reducing Δt checks for
aliasing from higher excitations. Increasing `substeps` checks Trotter convergence
at fixed Δt. Finer energy resolution alone cannot correct either effect.

| Example | Qubits | Times | Logical settings | Shots |
|---|---:|---:|---:|---:|
| Four sites above, 1 eV | 8 | 20 | 80 | 320,000 |
| Eight sites, t=1, U=4, V=1.2, 0.1 eV | 16 | 190 | 1,520 | 6,080,000 |

### Accuracy and gate count at the default settings

The defaults (`substeps=1`, Δt = 0.25 fs, dimer preparation) favour shallow
circuits over accuracy. The table gives the noiseless error of the signed charge
map relative to exact evolution from the connected ground state, as a Frobenius
norm ratio. It also gives the two-qubit gate count of the longest circuit: the CX
count reported by `resource_summary()`, and the CZ count after Qiskit's level 3
transpilation to rz, sx, x, cz on a line of qubits.

| Example | `substeps` | Preparation | Trotter | Both | CX reported | CZ on a line |
|---|---:|---:|---:|---:|---:|---:|
| Four sites above, 1 eV | 1 | 10.9% | 10.9% | 17.1% | 1,272 | 722 |
| Four sites above, 1 eV | 2 | 10.9% | 2.7% | 11.9% | 2,526 | 1,406 |
| Two-site IBM example, 2 eV | 1 | 0% | 7.1% | 7.1% | 309 | 177 |
| Two-site IBM example, 2 eV | 2 | 0% | 1.9% | 1.9% | 609 | 337 |

Doubling `substeps` cuts the Trotter error about fourfold and doubles the gate
count. The preparation error is a property of the dimer product state and does
not shrink with more steps. It vanishes for two sites, where the dimer is the
ground state. Reproduce these numbers with `experiment.reference(preparation=...,
evolution=...)`. The four-site circuits are deep for current hardware without
error mitigation. The hardware example below uses two sites for that reason.

Each setting uses 4,000 shots by default. Depth bounds and CX counts refer to
the explicit rz, sx, x, cx basis before routing. The noiseless statevector backend
shares circuit prefixes and samples independent multinomials from Aer probabilities
at each time. The summary distinguishes logical settings (`circuits`) from circuits
sent to the simulator (`backend_circuits`). It supports up to eight sites. For individual measured circuits use
`get_backend("simulator", simulation_method="automatic")`. The batch path also
accepts QuScope's IBM backend with a configured runtime account. Inspect
`experiment.resource_summary()` and `experiment.plan.circuits()` before a hardware
run. Calling `run` with that backend submits jobs. Results include backend name
and available job IDs. Hardware routing and calibration are device-specific.

### IBM execution and retrieval

Install `pip install -e '.[ibm]'` and configure a saved
[IBM Runtime account](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/qiskit-runtime-service).
The four-qubit example uses the two-site Hubbard model with t = 1 eV, U = 2 eV,
2 eV resolution and a 0.25 fs time step. Run it locally first.

```bash
python examples/eels_ibm.py
```

Only `python examples/eels_ibm.py --submit` submits a hardware job. It selects
an Open Plan instance, submits 22 circuits with 1,024 shots each, prints the
job ID and exits without waiting. Record that ID. Then use
`python examples/eels_ibm.py --job-id JOB_ID --output counts.json` for that
same experiment. This checks status without resubmission. Once complete, it saves
logical counts and compares the signed map and zone-edge peak against exact
evolution. The small run checks execution and readout. Its limited time window
and sampling budget constrain the spectral accuracy.

For a custom experiment, pass `get_backend("ibm", device_name=processor,
instance=instance_crn)` to `MomentumEELS`. `run` submits one job and waits for
it. To return while the job is queued, submit and retrieve separately.

```python
experiment = MomentumEELS(model, backend=get_backend("ibm", instance=instance_crn))
job_id = experiment.submit()                 # one job, returns immediately

# Later, also from a new session with the same settings:
print(experiment.backend.job_status(job_id))  # QUEUED, RUNNING, DONE, ...
result = experiment.retrieve(job_id)          # submits nothing
```

`retrieve` raises `RuntimeError` until the job is done and `ValueError` if the
job's circuit count or shots differ from the experiment. It also recovers a
`run` that was interrupted after submission. The job ID is in the error message
and in `backend.last_job_id`. `EELS` has the same `submit` and `retrieve` methods.
Retrieved results do not record routed depth or gate counts. The backend uses
`ibm_quantum_platform`. Omitting the device selects a least-busy operational QPU.
The general backend can use paid plans. Select the instance explicitly to control
which plan is used.

## Positive-loss and spatial references

`experiment.reference(preparation="ground")` or `"dimers"` uses the sparse
Hamiltonian in a fixed particle sector for up to eight sites. It uses the same
signed filter as the circuit experiment. Add `evolution="trotter"` for up to four
sites to isolate product-formula bias without shot noise. For up to six sites, the dense Lehmann
sum below gives the connected positive-loss ground-state spectrum directly.
It omits the elastic ground-state transition.

```python
from quscope.eels import angle_to_qa, collection_average, lehmann, mixed_response
from quscope.eels.experimental import stem_response

site = lehmann(model, result.energy_ev, energy_resolution=1)
mixed = mixed_response(site, result.qa, result.qa)
positive = np.einsum("qqe->qe", mixed).real
slit = angle_to_qa([1, 3], voltage=200e3, spacing_angstrom=model.spacing_angstrom)
collected = collection_average(result.qa, positive, slit)
scan = stem_response(site, site_pixels=[[8, 16], [13, 16], [18, 16], [23, 16]],
                     scan_pixels=[[i, 16] for i in range(32)],
                     q=[[0, 0], [1, 0]], grid_size=32, pixel_size=0.5)
```

The two-sided Fourier projection preserves interference between q and q′ using
the chain midpoint as origin. For background on the quadratic form see
[Löffler, Motsch and Schattschneider](https://pubmed.ncbi.nlm.nih.gov/23685171/).
The slit average accepts a relative efficiency per momentum and uses the
small-angle parallel-beam conversion qa = 2πaθ/λ with θ in radians.

The exploratory STEM projection uses QuScope's focused incident probe, sampled
at the specified pixels, and outgoing plane waves in radians per Å. Its axes
are scan position, outgoing wavevector and energy. Use a Hermitian spectral matrix.
Raw kicked responses can lack reciprocity. The projection omits multiple scattering,
longitudinal transfer, Coulomb weighting and detector calibration. Its output is
in model units. For sampled transition densities, `transition_form_factor`
(also in `quscope.eels.experimental`) takes
volume-weighted complex amplitudes and evaluates the finite-q exponential or one
Cartesian expansion term. Order 1 is dipolar. Order 2 includes the full quadratic term.

## Small spectral circuits and hBN

Import everything from here on from `quscope.eels.experimental`.

The dense circuit builders are independent of the local-kick workflow. They take
a Hermitian matrix of dimension 2ⁿ. `hadamard_test` gives a real or imaginary
autocorrelation via the last qubit's Z expectation. `phase_estimation` returns
a circuit and energy bins for a supplied half-open interval. `block_encoding`
uses one flag qubit and returns the circuit and normalization. Its upper left
block equals H divided by that normalization. These use classical matrix
operations to construct small unitaries. They provide checks on spectral readout
and carry no scalability or quantum advantage claim.

Run `python examples/eels_hbn.py path/to/Figshare.zip` with the
[Liu et al. Figshare v1 archive](https://doi.org/10.6084/m9.figshare.30960242.v1).
The example checks the archive checksum and uses the theory columns in M–Γ–K
order. At 17 anchors it fits nonnegative areas to three tabulated branches and
five fixed lines at 6.8, 7.6, 8.0, 8.3 and 8.6 eV with σ = 0.15 eV. A Householder
reflection assigns normalized line weights to the zero-state probe. Matrix
elements interpolate linearly along the path. The relative basis is a model
choice. Experimental intensities play no role in the fit.

On the 14 withheld columns, the relative Frobenius error after peak normalization
over 5.5–8.5 eV is 16.94% for the eight-state model and 15.32% for direct intensity
interpolation. Ideal seven-bit phase estimation and exact diagonalization both
put the Γ maximum at 6.297 eV on the native grid. This checks a calibrated
effective model. Predicting microscopic hBN excitations remains an open task.

The local-kick protocol, spin analysis and hBN benchmark follow the
`q-resolved-eels` project by Sean D. Lam and Roberto dos Reis. The accompanying
MIT notice is in `src/quscope/eels/LICENSE`.

## A momentum scan from one return amplitude

Run `python examples/eels_dispersion.py` for a local Qiskit comparison. The
`BrightState` family has a real one-excitation matrix H. Momentum changes its
energy on the optically active state b by s(q). Other entries and the probe
remain fixed. A phonon-assisted state can be represented by an additional
mode with its own energy and coupling. The same Hamiltonian also describes
mixing of electronic resonances, so fitting this form cannot assign a phonon.

`model.circuit(n, part, shift_ev=s)` prepares the vacuum and an excitation on
wire zero with equal amplitudes. Phase gates and symmetric XX+YY hopping
steps conserve excitation number. X and Y read out the real and imaginary
parts of the return at time index n relative to the vacuum. There is no
controlled evolution. Use `returns_from_counts` with one pair of one-bit count
dictionaries per positive time in X,Y order. The initial value is exactly one.

Let p be exp(−i Δs Δt / ℏ), with Δs the desired energy shift minus the one
used in the circuit. If c is the reference return, the shifted record obeys

    b[0] = 1
    b[n] = c[n] + (p − 1) sum(c[n−j] b[j] for j in range(n))

This follows by inserting the single-state phase once per step. The identity is
exact at finite time for this symmetric split, including arbitrary fixed mixing
among the remaining states. Test the time step separately against unsplit
dynamics. Apply `loss_kernel` after `shifted_returns`. It uses a Lorentzian
half width, a Gaussian full width and a rotating energy reference, all in eV.
The output is a relative spectral density without a detector or screening model.

`scan_jacobian` gives derivatives with respect to every real and imaginary
setting. `allocate_shots` distributes a budget using their norms. If the
derivatives come from a pilot, count its cost. The same noise affects all
momenta. Check finite-shot bias and instability as the shift grows. Reusing
a record reduces the number of distinct circuits under the projector assumption.
It does not imply a quantum speedup. Additional dispersing modes, a varying
probe or a change of damping within the evolution need separate checks.

### Choosing where to acquire the next return

Run `python examples/eels_adaptive.py` for a two-block example using Qiskit's
local `StatevectorSampler`. It uses no cloud account. The example constructs
the reference solution only after sampling.

```python
from quscope.eels.experimental import AdaptiveScan

scan = AdaptiveScan(shifts_ev, reference_shift_ev, dt_fs, kernel, shots)
for stage in scan.run(acquire, blocks=3, max_direct=4):
    print(stage.counts, stage.spectra.shape)
```

Provide distinct energy shifts for at least four target momenta, a reference
inside their span, the same time step and complex kernel used above, and an
integer `shots` array of shape (positive times, 2) in X,Y order. The callback
`acquire(block, sources)` returns complex records of shape (len(sources),
positive times + 1) including the exact initial one. Indices start at zero.
Use `scan.source_ev[i]` as the circuit shift for source i. The last index
`scan.size` denotes the reference. Each repeated index needs fresh samples.

One block costs `scan.size * shots.sum()` signal shots. The first call buys
the two endpoints and approximately the square root of the number of targets
in reference repeats. It counts towards block one. The second call completes
that block and subsequent calls acquire one block each. Iteration controls
when the callback is invoked. Supply `max_direct` to limit distinct measured
targets over the whole scan, including the endpoints. Every measured source
may contribute to every target. `stage.weights` has axes (source, target),
`stage.returns` has axes (target, time), and `stage.spectra` has axes
(target, energy). The output is cumulative.

The design balances linearized shot variance against excess disagreement
between the reference prediction and measured targets. This assumes equal
record cost, a single dispersing probe energy and stable acquisition
conditions. The empirical penalty cannot detect errors common to all
settings or a hidden change between measured points. Compare against
fixed schedules using the same reconstruction before attributing a gain
to adaptation.

### How would the signal respond to a partner energy change?

For a bright state and a single partner, call
`derivative = (partner_derivative(projected, model.dt_fs) @ kernel.T).real`
on the bare returns from `shifted_returns`. This differentiates the spectrum
with respect to the partner energy, holding the probe energy, coupling and
filter fixed. The units are per eV squared for a normalized spectral density.
No additional circuits are needed. The same shot noise enters the spectrum
and the derivative. Validate the quadratic estimator at finite shot count.

The perturbation shifts **every** configuration orthogonal to the probe by
the same amount. It can represent one phonon of fixed energy on the partner
if that assignment holds. For multiple phonons the physical derivative
weights each configuration by its occupation and this formula generally fails.

### When several states disperse together

`valley_phonons(bright_ev, valley_ev, phonon_ev, coupling_ev, cutoff)`
builds a zero-temperature model at fixed total momentum. Each allowed
pair of phonon occupations labels a mode, with the exciton taking up
the remaining crystal momentum modulo 3K. The first two-phonon sector
includes a pair with zero net momentum. It experiences the same shift
as the initial excitation. For this model a scalar record is incomplete.

```python
from quscope.eels.experimental import (
    BrightState, valley_phonons, projected_statevector, shifted_blocks
)

h, modes, occupations = valley_phonons(6.60, 6.75, 0.104, 0.10, cutoff=2)
model = BrightState(h, dt_fs=0.4, reference_ev=6.9)
record = projected_statevector(model, modes, 100)
returns = shifted_blocks(record, [0.0, 0.15, 0.3], model.dt_fs)[:, :, 0, 0]
```

The matrix recurrence uses the same formula with matrix products in the
written order. `projected_circuit` prepares one input column and reads
all destination wires in the same basis. `projected_from_counts` accepts
[time][column][X or Y] count dictionaries and returns the record with
within-setting covariance. With r modes sharing the energy shift, this
takes 2r settings per positive time. The unary circuit needs one wire per
occupation pair. Check the phonon cutoff, shot cost and rank before
choosing it over independent momentum scans. The numbers in this example
are illustrative and the construction is independent of a phonon assignment
for any experimental peak.

### Checking a truncated momentum update

In a large model you can freeze the **shift** on some modes at the
reference momentum while leaving those modes in the Hamiltonian.
`omitted_shift_bound(reduced_h, omitted, delta_ev, energy_ev, hwhm_ev=...)`
returns a classical spectrum and an upper bound on its absolute error.
The reference problem adds delta_ev to the omitted diagonal entries.
For real symmetric H, write G for the reduced resolvent, Q for the omitted
projector and b for the probe. At Lorentzian half width η > 0 the bound is
|δ|(1+|δ|/η) ‖QGb‖²/π. The optional Gaussian full width convolves both
terms. The calculation uses classical diagonalization for validation.
It covers only the omitted shifts. The phonon cutoff, time discretization,
sampling error and model discrepancy require separate checks.

### Charge transfer between correlated units

Consider a periodic array of identical units, one of which can be excited.
A Hermitian charge operator D on a unit has zero ground-state mean and
weight W = ⟨D²⟩. The normalized probe is D|g⟩/√W. Projecting a nearest-neighbour
interaction J Dᵢ Dᵢ₊₁ onto this manifold gives a shift 2 J W cos(q) of that
probe. Here q is the transverse Bloch phase. The internal density pattern
stays fixed. This approximation drops multiple excited units and changes of
the ground state induced by J. It does not describe a general Hubbard lattice.

```python
import numpy as np
from quscope.eels.experimental import BrightState, collective_response, loss_kernel

# Illustrative isolated-unit returns. Supply measured many-body returns
# in their place for a correlated unit. Use an independently determined W.
m = BrightState([[1.0, .18], [.18, 1.5]], .2, 1.2)
c = m.statevector_returns(100)
k = loss_kernel(np.linspace(0, 2, 101), 100, .2, reference_ev=1.2, hwhm_ev=.15)
loss, dloss_dJ = collective_response(
    c, np.linspace(0, np.pi, 31), .2, k, weight=.24, coupling_ev=.1
)
```

`hubbard_step(sites, hopping_ev, onsite_ev, dt_fs)` returns one symmetric
step on two spin registers of an open chain. For a supplied probe-preparation
circuit on the same wires, `collective_circuit(preparation, step, steps, part,
phase_per_step=...)` implements the controlled interferometer. Use
`part="real"` and `part="imag"`. For initially normalized states use
C(0)=1. The reference phase per step is (Eground+Eframe) dt/ℏ.
Preparation, control overhead and the independent estimate of W are costs
of a hardware experiment. The analytic derivative holds W fixed.

For a step that leaves the empty register invariant with eigenvalue one,
`vacuum_reference=True` controls the preparation and its inverse while
the time steps are unconditional. The open-chain Hubbard step has this
property. Check the phase convention before using another circuit.

### Including the negative-frequency response

Projection onto one excited unit can give the wrong energy-weighted sum
over a full density spectrum. A separate inter-unit random phase approximation
(RPA) uses the same normalized return record at both signs of energy.

```python
from quscope.eels.experimental import coupled_susceptibility

energy = np.linspace(0, 2, 101)
km = loss_kernel(-energy, 100, .2, reference_ev=1.2, hwhm_ev=.15)
chi, derivative = coupled_susceptibility(
    c, np.linspace(0, np.pi, 31), k, km, weight=.24, coupling_ev=.1
)
retarded_loss = -chi.imag / np.pi
```

Both kernels use the same rotating reference and Lorentzian width.
Apply Gaussian resolution after computing the coupled response. The
denominator can amplify measurement noise near a pole. The RPA retains
the isolated-unit first moment in the continuum limit. A full interacting
array can change this moment through the ground state. Inter-unit RPA
is an approximation even with exact unit returns.

### One measurement axis for a retarded density response

For a Hermitian density autocorrelation with equal conjugate channels, the
commutator uses only the imaginary part of the return in the ground energy
frame. In `collective_circuit`, use `part="imag"` and
`phase_per_step=Eground * dt / HBAR_EV_FS`. If working in another rotating
frame, compensate its phase on the ancilla before measurement. Check that
the time step resolves the relevant unrotated frequencies. The following
example uses a synthetic single-pole record.

```python
import numpy as np
from quscope.eels.experimental import retarded_allocation, retarded_response, loss_kernel
from quscope.eels.experimental.dispersion import HBAR_EV_FS

dt = 0.1
n = np.arange(1, 161)
energy = np.linspace(0, 6, 301)
k = loss_kernel(energy, len(n), dt, reference_ev=0, hwhm_ev=.2)
shots = retarded_allocation(np.linalg.norm(k[:, 1:].imag, axis=0), n,
                            budget=200_000, step_budget=8_000_000)
sine = np.r_[0., -np.sin(1.7 * n * dt / HBAR_EV_FS)]
chi, slope = retarded_response(sine, np.linspace(0, np.pi, 31), energy, dt,
                               weight=.24, coupling_ev=.1, hwhm_ev=.2)
loss = -chi.imag / np.pi
```

The allocator returns production shots per time. Optional `pilot_hits`
counts +1 outcomes from `pilot_shots` shots per setting. The allocator
debits both caps for the pilot. Acquire fresh production outcomes.
The variance proxy is for the isolated loss. The coupled response uses
interchain RPA and the same stability assumptions as above.

### When does repeating a shared scan help?

`fit_reuse(direct, reuse)` in `quscope.eels.experimental` takes equally
shaped arrays of real maps with paired calibration blocks on axis zero.
At least two independent blocks at equal cost are required. The returned
`.choose(k)` compares expected squared errors of averages of k new
reconstructed maps relative to the mean direct measurement. Inspect
`.contrast(k, signed=True)` for the unclipped cross-product estimate.
The transfer to new jobs assumes stable errors. Systematic error in the
direct scans can reverse the ranking against noiseless dynamics.

### Can any energy shift explain these records?

Use an independent discovery block and validation block of raw X+iY
measurements, with the reference row first. The other rows are the same
checked momenta in both blocks. Include the exact unit return at time zero
and use uniform positive times. A validation budget can be a scalar or a
table indexed by source, positive time and quadrature.

```python
from quscope.eels.experimental import audit_reuse, guarded_scan

audit = audit_reuse(discovery, validation, delta_ev, dt_fs, validation_shots)
print(audit.verdicts)
```

Each `delta_ev` is the proposed energy relative to the reference. The
algorithm projects the convolution identity onto two time patterns chosen
on discovery data. It tests those patterns on validation data against
both the proposed shift and the whole unit circle of possible phases.

- `check_shift` rejects the specified shift. A different shift remains possible.
- `beyond_shift` excludes every constant shift of the probe energy.
- `unresolved` gives insufficient evidence against the proposed model.

The default 0.05 error budget covers the family of checks in **one**
validation block with independent bounded shots. The reference can be
shared across checks. Use disjoint data for discovery and validation.
Keep calibration fits, windowing and clipping out of the raw inputs.
A device error that varies with momentum can also cause a rejection.
Set `bias_bound` to an independently justified upper bound on the absolute
complex error per mean, scalar or [source, positive time]. Account for
uncertainty in that bound separately. A pass leaves unsampled changes open.

To acquire data, supply a callback `acquire(indices, shots_per_axis)` that
returns one fresh raw record per requested index, with that many shots
per quadrature and positive time. For example, on a thirteen-point grid,

```python
result = guarded_scan(acquire, shifts_ev, 6, [0, 3, 9, 12], dt_fs,
                      shots=4096, discovery_shots=1024)
print(result.audit.verdicts, result.shots_per_axis)
spectra = (result.returns @ kernel.T).real
```

The policy reserves one full record per grid point on average. Either kind
of rejection sends the remaining budget to all unmeasured points. Otherwise
the reference receives those shots and supplies the unmeasured returns.
The measured points retain their own data. The budget counts shots at
fixed depth and assumes equal circuit costs at all momenta.

### Which measured reference states are sufficient?

Use `channel_returns(record, shifts_ev, dt_fs)` for an update that can
move different states by different amounts or mix them. Supply a reference
matrix of bare return amplitudes [time, destination, source], starting at
the identity. Each Hermitian matrix in `shifts_ev[q]` defines an energy kick
before the common reference step. The returned axes are [q, time, destination,
source]. The position of the kick matters for mixing terms.

Use `select_channels` to acquire only the entries needed for a proposed
model. In this example a second direction can disperse independently.

```python
import numpy as np
from quscope.eels.experimental import ChannelModel, select_channels

x = np.cos(np.linspace(0, np.pi, 25))
x[12] = 0
single = ChannelModel("probe", (0,), x[None, :, None, None], [[0.1]])
terms = np.stack([x[:, None, None] * np.diag(p) for p in ([1, 0], [0, 1])])
pair = ChannelModel("partner", (0, 1), terms, [[0.1, 0.0]])
result = select_channels(acquire, [single, pair], 12, [0, 24], training,
                         [6, 18], validation, 4096, 0.2, tolerance=0.04)
print(result.verdict, result.acquired)
if result.selected is not None:
    print(result.selected.name, result.selected.parameters_ev)
    spectra = (result.selected.returns @ kernel.T).real
```

Each call `acquire(pairs)` returns [pair, time] bare complex reference
measurements in the requested (destination, source) order. Start at the
corresponding identity entries. Training uses two direct records here.
Validation is a [2, 2, time] array with two independent halves, each with
4,096 shots per positive time and quadrature at each check. All records
include lag zero. Use raw X+iY means from independent binary measurements.
Fix the candidates, possible acquisitions and fits independently of
validation. A validation decision can stop further acquisition.

The interval bounds the root mean square complex discrepancy across the
check points and positive lags. A result of `resolved` places the selected
fit inside tolerance and all smaller fits outside it. With `ambiguous`,
a smaller fit remains possible. With `abstain`, no candidate passed.
Always inspect `result.fits` for competing explanations. These are
statements about the specified fitted models at the measured checks.
A different basis, a different functional form or an unmeasured momentum
can give a different answer. `bias_bound` optionally allows a uniform
absolute complex bias at the checks. Count each requested ordered
transition in the acquisition cost unless your circuit measures several
destinations together.

### Distinguishing dynamics from shared measurement error

Use `response_circuit` for the X and Y quadratures of a real single-excitation
model. The companion circuit conjugates all evolution phases, including
the kick, in the same gate order. Keep raw quadratures. The audit flips
the sign of Y on the second orientation.

```python
from quscope.eels.experimental import BrightState, response_circuit

model = BrightState([[6.61, 0.16], [0.16, 6.86]], 0.7, 6.90)
circuits = [
    response_circuit(model, [0.12, 0.32], 7, axis=axis, conjugate=reverse)
    for reverse in (False, True) for axis in "XY"
]
```

Build ordered forecasts on independent training records, for example with
`channel_returns`. Omit lag zero from every array below. A known pilot
with measured quadratures can give a working calibration via
`fit_control_transfer(ideal_pilot, measured_pilot)`. Use its
`correct_training` method only on training and reference records.
Use raw validation data for the audit.

```python
from quscope.eels.experimental import audit_dynamics

result = audit_dynamics(
    {"unchanged": baseline, "probe": probe, "partner": pair},
    ideal_controls, signals, controls, shots=256,
    control_shots=[512, 256], tolerance=0.12, alpha=0.01,
    control_forecast=predicted_first_control,
)
print(result.outcome, result.selected, result.baseline_excluded)
```

Each forecast is a complex array of shape (momenta, lags). The known
controls have shape (controls, lags). Use at least two distinct controls
and two momenta. The raw arrays have axes (orientations, two halves,
rows, lags) where rows index momenta or controls. Use independent shots
per quadrature, half, orientation, row and lag. The optional control forecast
has shape (orientations, lags) in decoded coordinates. It must be fixed
independently of validation. Its transfer check and a lower limit on
measured control contrast guard against unreliable calls.

At each lag the test allows one common complex gain and offset for signals
and controls. It bounds the remaining joint error in units of RMS per signal
entry. `bias_rms` adds a user-specified discrepancy budget in the same units.
Bounds assume independent binary shots and stationary means and apply to
the supplied predictions within a single call. They do not certify the
Hamiltonian. Inspect `checks` for the raw and adjusted error intervals.

With one orientation, a changed fit is only a `change_candidate`. With two,
`change_supported` requires both orientations to accept the same fit and
exclude all simpler ones. An `encoding_conflict` is evidence of sensitivity
to the circuit. Even conjugate circuits cannot distinguish a coherent fault
that follows the programmed sign and implements exactly the same evolution.
An unsupported result calls for independent measurements.

### Comparing physical assignments and circuit conjugates

Measure a momentum scan on two assignments of the probe and partner.
Conjugate the evolution on each assignment without reversing gate order.
Keep the raw Y quadrature. Use three or more known control returns, for
example z, −z and iz with z a rotating unit phase. Acquire each row
independently. An extra control tests whether one gain and offset per
lag can describe the control data.

```python
from quscope.eels.experimental import audit_placements

result = audit_placements(
    {"base": baseline, "probe": probe, "partner": pair},
    ideal_controls, signals, controls, shots=2048,
    layouts=[(80, 81), (81, 80)], tolerance=0.04, alpha=0.01,
)
print(result.selected, result.outcome)
print(result.sign_conflict, result.layout_conflict)
print(result.contrast("partner"))
```

Here the two layouts give the physical wires in logical probe, partner
order. Validate their final positions at the phase gates. The example
uses 2,048 independent shots per quadrature, half, layout, sign, row
and lag. The measured arrays are complex X + iY with those last five
axes ordered as (layout, sign, half, row, lag). Sign runs from the
original to its conjugate. Use two independent halves, omit time zero
and index rows by momentum for signals or by control for controls.
Forecasts and ideal controls have shape (rows, lags). Fit the forecast
list in increasing complexity before accessing any validation records.

The decision requires each implementation to select the same response.
A conflict requires explicit acceptance and rejection of one prediction
across an edge differing in just one factor. The optional contrast tests
a single forecast even when model selection abstains. Positive gaps
indicate different adjusted errors. Missing comparisons return None.
A control failure blocks both conclusions. Differences in gain can affect
misfit for inaccurate forecasts. An error following both the sign and the
logical role is indistinguishable from a real change in this test.

For a small many-body example, `marked_return` places two phase markers
after the data register. Provide a real preparation mapping addresses
1 and 2 to orthonormal probe and partner vectors and fixing vacuum.
Supply the conjugated data step yourself for the second sign.
`assignment=(1, 0)` exchanges the physical marker slots.
`wire_error_ev` is always indexed by slot and allows controlled tests.
Compilation and dense state preparation costs require separate evaluation.

### Testing directional changes between circuit implementations

Use `response_witnesses` for fixed response hypotheses, for example a
physical change and an alternative that reverses when a phase is
implemented using X gates. Obtain the predictions independently of the
validation records. Decode any conjugated cells before this call.

```python
from quscope.eels.experimental import response_witnesses

audit = response_witnesses(
    {"physical": shifted, "wire": wire_error, "pulse": pulse_error},
    known_controls, signals, controls, shots=192,
    bias_rms=0.08, control_tolerance=0.12, alpha=0.01,
)
print(audit.outcome, audit.possible, audit.excluded)
```

The numerical budgets above illustrate one development study. Each forecast
has axes (implementation, momentum, lag). The two measured arrays use
(implementation, half, row, lag) with independent X and Y samples in
each of two halves. The control standards have axes (control, lag).
Use at least three standards with contrast at every lag.

The test estimates complex gain and offset from the measured controls.
It projects residuals along the difference between two predictions,
accounting for shared control shots exactly once per coefficient.
An exclusion requires the projected discrepancy to exceed a simultaneous
shot bound plus the specified RMS model allowance on every active subset
used for comparison. The shot bounds assume independent stationary
binary measurements and apply within one call. Identical responses cannot
be distinguished. Failure of either control gate withholds the result.
A signal-specific distortion beyond the allowance can invalidate an
interpretation even when controls pass.

### Checking the size of a surviving forecast's residual

A one-sided exclusion looks for a residual pointing towards another
forecast. A discrepancy in the opposite direction can leave the first
forecast as the only survivor. To check both signs, repeat the analysis
on the same inputs with the number of planned records in the family.

```python
from quscope.eels.experimental import audit_response_residuals

check = audit_response_residuals(
    {"physical": shifted, "wire": wire_error, "pulse": pulse_error},
    known_controls, signals, controls, shots=192,
    bias_rms=0.08, control_tolerance=0.12, records=36, alpha=0.01,
)
print(check.decision.outcome, check.decision.possible, check.flagged)
```

Include records that fail controls in the planned count. Use the same
number of candidates per record. The original decision still applies
per record. The additional intervals in `check.bounds` cover both signs
of every ordered projection across the family under the same sampling
assumptions. A lower bound above the allowance flags a survivor. A small
projection cannot rule out an error orthogonal to the tested directions.
The check cannot separate errors in the forecast, controls or signal.

### Measuring a spectral fraction at finite time

Use a nonnegative spectral measure with unit mass on an equally spaced
midpoint grid. Specify the fraction as one weight per grid point. This
example uses 256 channels on 0.18–1.78 eV with a smooth transition around
0.50 eV. The cosine expansion uses the lower band edge as the phase origin.

```python
import numpy as np
from quscope.eels.experimental import plan_window, window_circuit

energy = 0.18 + 1.6 * (np.arange(256) + 0.5) / 256
weight = (1 + np.cos(np.pi * np.clip((energy - .38) / .24, 0, 1))) / 2
plan = plan_window(weight, bandwidth_ev=1.6, degree=24, shots=65536)
# One circuit per positive lag for a calibration distribution p.
p = np.ones(256) / 256
circuits = [window_circuit(p, k) for k in range(1, 25)]
print(plan.dt_fs, plan.shots, plan.grid_error)
```

For the recorded ancilla-zero counts call `plan.estimate(counts)`. For a
difference use a two-row array and `contrast=[-1, 1]`. Combine repeated
uses of the same record first. The interval includes finite-grid approximation
and binary sampling error. The guarantee assumes the indicated support,
independent stationary shots and unbiased implementation. Loading a known
spectrum is for calibration. In that case direct integration is cheaper.

### Testing a shift or a common broadening kernel

Use `return_probability_circuit(preparation, evolution)` on two normalized
states at identical times. The probability of an all-zero result equals
the squared magnitude of the return amplitude. A uniform energy shift
preserves it. Convolution of one measure with a probability distribution
can only decrease it. Evidence of both signs at different times excludes
both directions of this model for the supplied measures.

```python
from quscope.eels.experimental import audit_broadening

check = audit_broadening([[5000, 1200], [5600, 550]], shots=10000)
print(check.change, check.radius, check.crossing)
```

Each row gives all-zero counts for the same list of times. Set `records`
to the number of planned pairs of this length. The bounds cover binary
sampling only. A finite energy cut after broadening can itself generate
a crossing. Control band edges, apparatus response and drift separately.

### Predicting a finite-temperature return from a Hamiltonian

The experimental thermal module constructs a density probe in occupation space.
For a real symmetric Hamiltonian H, let G = exp(−βH/2)/√Z. The unfiltered
probe matrix is A = D G for a diagonal Fourier density D. A dimensionless
loss window acts on A through the commutator X ↦ H X − X H. Its amplitude
includes √(1 − exp(−βω)) on positive losses. The squared norm before
normalization measures the weight retained by the selected probe.

```python
import numpy as np
from quscope.eels.experimental import (
    HubbardLadder, LossBand, density_probe, return_amplitude, thermal_root,
)

ladder = HubbardLadder(length=3, per_spin=3, interaction=4.0)
h = ladder.matrix()
density = ladder.density(0, np.pi)
step = ladder.sector_step(np.pi / 256)
early = np.linalg.matrix_power(step, 64)
late = early @ early @ early
for beta in [1.0, 4.0]:
    root = thermal_root(h, beta)
    a, weight = density_probe(
        h, root, density, beta=beta, band=LossBand(0.45, 4.45, 0.25), degree=2048
    )
    print(weight, [abs(return_amplitude(a, u))**2 for u in (early, late)])
```

Energies are in hopping units and times in ℏ/t. The example uses an open
three-rung ladder. Fixed spin populations remove the need to sample thermal
sectors. Omitting the band returns the full structure factor including gain
and possible elastic weight. The two normalized distributions need not
change in the same way. Check the Chebyshev degree, retained weight and
time step before interpreting a small difference.

`thermal_return_circuit(preparation, evolution)` prepares a two-register
state, applies U and its complex conjugate, undoes preparation and measures
all wires. The amplitudes must be the column-wise vectorization of A in
the encoding used by U. For the physical Jordan–Wigner step, embed the
sector on the indices `ladder.states` of **each** register. The compact
contraction in the example omits that embedding. Both paths have classical
preparation cost proportional to at least the square of the sector dimension.
Use small systems. A shot interval from `audit_broadening` omits preparation,
filter, time discretization and hardware bias.

### Reusing return measurements at different momenta

For a probe supported on L consecutive sites or rungs, write
A(q) = Σ exp(iqx) Aₓ. Its weight W(q) is the squared norm. The unnormalized
return C(q) is the expectation of the same propagation in A(q). If both
functions are even in q, W and C are polynomials in cos(q) of degree at
most L − 1. Consequently W²R = |C|² has degree at most 2L − 2. This gives
an exact interpolation formula for reciprocal systems using 2L − 1 nodes.
A normalized return probability alone need not be a polynomial.

```python
import numpy as np
from quscope.eels.experimental import momentum_rule

# Provide separate known probe weights for the two temperatures at jπ/4.
grid = np.linspace(0, np.pi, 101)
weights = np.ones((2, 5))  # constant weight example
rule = momentum_rule(3, grid, weights)
hits = np.tile([[[1200, 1600]], [[1800, 1000]]], (1, 5, 1))
result = rule.estimate(hits, shots=4096, alpha=0.01)
print(grid[result.crossing])
```

Enter all-zero counts in temperature, node, time order. The change is
second minus first. The simultaneous bounds cover the finite grid given
the weights and independent binary trials at the nodes. Include extra
model bias per change with `tolerance`. Confirm reciprocity separately
and keep the transverse momentum, propagator and filter fixed. Near a
weight zero small errors can dominate. The function checks the degree
of the supplied weights but cannot verify symmetry from those samples.

The scope of the 2L − 1 count is narrow. It assumes a fixed evolution,
equally spaced positions, a reciprocal response and known positive total
weights W. Then 2L − 1 distinct values of cos(q) recover the normalized
squared return at one nonzero lag, and `momentum_rule` takes them
equally spaced in q from zero to π. One node fewer is not enough in
general: for any 2L − 2 fixed nodes there are two positive two-line
spectra that agree at every node and differ elsewhere, which
`tests/eels/test_sampling_limits.py` constructs for L = 2 to 8. That
lower bound is about arbitrary positive spectra at fixed nodes. It is not
a bound on shots, it says nothing about an advantage over classical
computation, and a specific Hamiltonian may need fewer nodes. Do not
apply the interpolation to magnetic directional data or to a
momentum-dependent propagator.

`python examples/eels_ladder.py` runs the whole chain on a three-rung
Hubbard ladder with two electrons per spin and U = 4. It builds the warm
and cold probe weights from the Hamiltonian, draws counts at five momenta,
fills in 101 and compares with a direct contraction at each of them. With
262,144 shots per setting the cold minus warm change at q = 0.98π is −1.605
points at the early time and +37.397 at the late time, against −1.585 and
+37.581 without sampling, and 17 momenta change sign between the two times.

To use other momenta, pass 2L − 1 cosines to `node_design`:

```python
from quscope.eels.experimental import node_design, reciprocity_margin

nodes = np.array([0.1, 0.9, 1.4, 2.2, 3.0])
design = node_design(3, grid, weights_at_nodes, np.cos(nodes))
result = design.rule.estimate(hits, shots=4096)
print(design.condition, design.amplification.max())
```

The cosines must be strictly decreasing, so the nodes run from small to
large q. `design.rule` is an ordinary rule. `condition` is the condition
number of the collocation matrix and `amplification` is the factor by which
equal, independent node errors grow at each target momentum. A design above
`max_condition` (default 10⁶) is rejected. The spread above has condition
number 1.9 and amplification at most 1.2 for constant weights. Five nodes
at 0.1, 0.2, 0.3, 0.4 and 0.5 have condition number 2 × 10⁷, are rejected
by default, and would amplify node errors several million times more. When evenness in q is in doubt, measure a
few settings at both +q and −q and call
`reciprocity_margin(forward_hits, backward_hits, shots)`. A negative margin
rules the interpolation out. A positive one only fails to find a difference
at the settings supplied.

### Distinguishing missing and hidden excitations

The experimental `visibility` module compares a uniform sector trace and
a set of momentum probes of the same Hamiltonian. Each measured record is
a (degree + 1, 3) integer array. Its columns count positive, negative and
failed-herald outcomes. Keep every failed trial. Use a support that encloses
the full spectrum and probabilities on a common absolute scale. The example
uses one optical level, phase cancellation at one momentum and constructive
interference at a second. Energies are in meV.

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.linalg import expm
from quscope.eels.experimental import visibility as vis

bank = vis.band_bank((0, 260), 128, [195], 24)
h = 97.5 * np.array([[1., -1.], [-1., 1.]])
rng = np.random.default_rng(724)
trace = QuantumCircuit(2)
trace.h(0)
trace.cx(0, 1)
probe = QuantumCircuit(1)
probe.h(0)
alternate = probe.copy()
alternate.z(0)

def record(prep):
    rows = []
    for t in bank.times:
        qc = vis.return_circuit(prep, expm(-1j*t*h), system=[0], measure=False)
        p = Statevector(qc).probabilities([prep.num_qubits])
        rows.append(rng.multinomial(32768, [*p, 0]))
    return np.array(rows)

mass = [vis.weight_intervals(bank, record(qc), family=3)[0]
        for qc in (trace, probe, alternate)]
result = vis.classify(mass[0], mass[1:], dimension=2)
assert result["decision"] == "momentum hidden"
```

Only a complete normalized trace with upper bound below 1/d can exclude
one level in a sector of dimension d. Supply `None` for missing trace data.
A level may be dark at all tested momenta. The algorithm keeps that case
separate from an empty band. To assess resolution, form two `line_bank`
objects at distinct Gaussian FWHM values with the same support, degree,
ordered uniform output grid and intrinsic Lorentzian half-width. Evaluate
`paired_contrast` at both widths with the same counts. Pass the two
triples together with sharp-band intervals, centres and radius to
`resolution_decision`. It checks for two separated weight intervals and
a change in two-peak prominence. Count all banks and records in `family`.
This test uses an assumed line shape. Uncertainty covers independent ideal
shots and filter approximation, excluding physical model, preparation,
background, digitization and hardware errors. A dark measured spectrum
alone cannot certify a missing state.

### Testing a directional band on wider kagome strips

The experimental `kagome_strip` module extends the same model on the side opposite
the probe. Each block adds six spin-polarized orbitals. An ideal measurement
uses one circuit per shot and records every occupation. The random schedule
below targets the signed area in one band. Every circuit starts with a free
Slater determinant and turns on repulsion. Check the ramp separately.

```python
import numpy as np
from quscope.eels.experimental import StripDrive, star_strip, strip_plan

strip = star_strip(1)
model = StripDrive(strip, np.pi / 4, 2.5, 6)
times = .2 * np.arange(121)
plan = strip_plan(strip, 1.2, times, [.9, 1.1], .16, 6)
shots = plan.schedule(16_000_000, np.random.default_rng(122605))
t, j, s = np.argwhere(shots > 0)[0]
circuit = model.circuit(plan.sources[j], (1, -1)[s], 2 * t)
radius = plan.radius(int(shots.sum()), alpha=.005)
```

Use `plan.estimate(shots, ones)` with the sampled schedule. The last axis
of `ones` counts occupied bits in qubit order for each time, source and sign.
Enforce the particle-number assumption on the underlying process. Check
individual shot charges before aggregating. Do not silently discard leakage.
The radius covers randomized settings and independent ideal shots only.
It excludes state preparation, gate error, integration and model uncertainty.

With fixed charge the uniform source makes no contribution. Restoring
the original exponentially decaying amplitude concentrates shots near
the probe. All sites still enter the Hamiltonian. For `ribbon(3, 3, periodic=True)`
use compatible wave numbers such as np.pi/3. Set `translate=True` only when
both the state and dynamics preserve translation, including device errors.

### Deriving a directional charge response from a magnetic Hamiltonian

The experimental kagome module starts from a 12-site spin-polarized star.
Each triangle has the same signed phase. The hopping, bond length and ℏ are
one. The initial Slater determinant uses the occupied one-body orbitals.
An interaction ramp prepares a correlated state without an optical input.
The following short example computes one pair of retarded response columns
at time 0.2. It is a circuit check, too short to resolve spectral features.

```python
import numpy as np
from qiskit.quantum_info import Statevector
from quscope.eels.experimental import KagomeDrive, kick_columns, orbit_matrix

drive = KagomeDrive(np.pi / 4, 2.5, particles=4, step=.1, ramp_steps=80)
records = []
for site in drive.sources:
    for sign in (1, -1):
        state = Statevector(drive.circuit(site, sign, 2, measure=False))
        state.seed(791 + len(records))
        records.append(state.sample_counts(4096))
columns, shots = kick_columns(records)
assert orbit_matrix(columns).shape == (12, 12)
assert shots.sum() == 16384
```

For a spectrum, stack the columns and shot totals over a uniform clock
starting at zero. The study uses 121 samples spaced by 0.2, Gaussian
standard deviation 0.16 and 31 values of qa from 0.05 to 1.55.
Pass the columns and `side_probes(q)` to `loss_pair`. The causal spectra
retain the broadened negative-frequency partner. `directional_bands`
estimates signed integrals with a simultaneous ideal-shot bound.
`band_allocation` sets a schedule in advance. Set particles only when
shots stay exactly in that sector. No leakage postselection is implied.

For a static on-site potential use a 12-element `potential` tuple.
When it breaks sixfold symmetry, `drive.sources` contains all twelve sites.
Stack the decoded columns, swap the last two axes, then use
`unrestricted_bands`. Check state and device symmetry separately before
using rotational reuse. A finite ramp may fail to prepare the intended state.

The circular dipoles in `circular_response` use the same records.
`effective_hall` needs an explicit screening scale and returns a mask
of strictly absorbing channels for `surface_losses`. A finite-cluster
response by itself cannot assign a bulk permittivity, a physical energy
scale or a calibrated EELS cross section. The reference circuits are deep
and have been tested in simulation.

### Choosing a readout for a magnetic side face

For a half-space x < 0 with magnetization along z, compare the reduced
surface losses for +y and −y. The example uses rounded optical conductivities
in S/cm near 130 meV from [Okamura et al., Fig. 3](https://doi.org/10.1038/s41467-020-18470-0).
Energies are in eV and momentum magnitudes in inverse angstroms.
The local retarded calculation requires vacuum-evanescent momenta.

```python
import numpy as np
from qiskit.quantum_info import Statevector
from quscope.eels.experimental import hall_circuit, hall_scan, optical_tensor, surface_losses

q = np.geomspace(.0005, .01, 31)
eps, g = optical_tensor(.13, 1447 + 98j, 304 + 776j)
theta, rule = hall_scan(eps, g, .13, q).centred()
def read(t):
    p = Statevector(hall_circuit(eps, g, t, measure=False)).probabilities()
    return p[0] - p[1]

u = read(theta)
signs = rule.first_signs(u, 0.0)
if np.any(signs == 0):
    signs = rule.signs(u, 0.0, y=read(theta + np.pi/2), dy=0.0)
forward, reverse = surface_losses(eps, g, .13, q)
assert np.all(signs == np.sign(forward - reverse))
```

Zero radii are for exact statevectors. With independent ideal shots, use
a simultaneous radius sqrt(2 log(2m/alpha)/N) for each mean from N trials,
counting all potential settings m, including the optional second basis.
A zero sign means unresolved. For magnitudes, measure both axes and call
`rule.contrast(u, v)`. The model requires complex optical inputs. It can
be solved directly on a classical computer and omits spatial dispersion,
electron trajectories, domains and the detector.

For microwave charge splitters, `splitter_circuit(f_GHz, delay_ns,
relaxation_ns, "Y")` creates a coherent two-output model with a loss flag.
`read_splitter(counts)` reports all trials and conditions on flag zero.
The reference `output_axes(S41, S21)` requires calibrated physical port order.
`edge_interference_scan` takes relative phases for a coherent analyser. A port
phase has no intrinsic conversion to electron momentum.

### When charge motion has a direction

The simulated Hubbard square has one spin-up and one spin-down electron.
Reversing its flux gives identical single-momentum density spectra by
inversion and complex conjugation. A coherent pair of perpendicular probes
can distinguish the two Hamiltonians. This example computes the difference
of the cosine transforms of the two circular spectra. Time is in units of
ℏ divided by the hopping. Positive flux follows the sites around the square
counterclockwise from the lower left.

```python
import numpy as np
from qiskit.quantum_info import Statevector
from quscope.eels.experimental import circular_probe

value = 0.0
for helicity in (1, -1):
    circuit, weight = circular_probe(np.pi/2, 4.0, 3*np.pi/4, helicity, measure=False)
    p = Statevector(circuit).probabilities([0])
    value += helicity * weight * (p[0] - p[1])
assert np.isclose(value, -0.4222334611)
```

The two-qubit shortcut assumes the real rotationally invariant ground
state and uses a classically computed two-state Hamiltonian per helicity.
The four-qubit `transverse_circuit` evolves both positions. Supply
`transverse_counts` four independent records of kicks on one spin in
x+, x−, y+, y− order, with angles ±π/2. Each shot measures both spins.
A collective kick has a second harmonic and needs `kick_derivative` with
`collective=True` and angles +π/4, −π/4, +3π/4, −3π/4.

At half filling, particle–hole symmetry can extinguish this signal even
with a persistent current. To measure the effect of breaking inversion,
prepare the equilibrium state under a static potential gradient and use
`site_kick_circuit` on an even ring. Supply all up sites first, then all
down sites, with fixed equal populations. Repeat at both bias signs with
a fresh preparation. For each bias and time, `directional_counts` combines
one positive and one negative kick per site into the cosine transform of
S(q) − S(−q) for every requested q. The density has a 1/√L normalization.
Use half the difference between biases to remove a bias-independent offset.
Momentum estimates share shots. The spin shortcut requires spin symmetry.
These model observables omit beam geometry, specimen and detector effects.
A directional signal alone cannot determine a material's current.

### Measuring a departure from independent shifts

For a histogram with equal-width cells, crop the central energy band only
after applying a displacement. A fractional displacement mixes adjacent
integer crops before normalization. Their normalized mixtures lie in a
convex hull. A bounded real observable separates a target from this family.

```python
import numpy as np
from quscope.eels.experimental import (
    band_circuit, fit_shift_witness, shifted_band, shifted_records,
)

# Both calibration traces have 16 extra cells on each side.
m = 16
steps = np.pi * np.array([1., 3.]) / 256
phi = np.outer(np.arange(256) + 0.5, steps)
source = shifted_band(calibration_warm, m)
target = shifted_band(calibration_cold, m)[m]
witness = fit_shift_witness(source, target, phi)
gap = witness.separation(shifted_band(test_warm, m), shifted_band(test_cold, m)[m])
circuits = [band_circuit(calibration_warm, (0.5 - m) * step, step, sine=sine)
            for step in steps for sine in (False, True)]
```

A positive gap bounds the total variation distance of the target to every
allowed mixture from below. The model permits an energy-independent displacement
law within the supplied padding. Use held-out observations to assess a fitted
witness. Reverse the roles of source and target to check the opposite direction.

For a shot table ordered by circuit, ancilla, and unpadded energy bin, use
`shifted_records(counts, m, steps).evaluate(witness.coefficients)`.
This yields estimates, squared one-shot ranges summed within each crop and
the corresponding quadrature weights. The ranges are conditional on accepted
counts. Crops share shots. Correct for all inspected contrasts when reporting
simultaneous bounds. If energy bins are measured, the same histogram can be
analyzed directly at lower cost. These routines support calibration studies
and do not establish a quantum speedup.

### A single register for thermal return measurements

Project the Hamiltonian commutator on a **common** block Krylov space before
introducing the longitudinal momentum. Each block begins with all local
density probes. Keep their original amplitudes. Projecting each momentum
separately need not preserve finite spatial support. Here local probes
are [rung, D, D] matrices in the same occupation sector. To recover a
matrix from `density_probe`, multiply its normalized output by the square
root of the returned weight.

```python
from quscope.eels.experimental import (
    project_commutator, coherent_return, interference_plan, shared_ramsey,
    ramsey_circuit, calibrated_changes,
)
model = project_commutator(h, local_probes, blocks=5)
weights = model.weights(0.98 * np.pi)
coherent = coherent_return(model.energies, weights, np.pi / 4)
plan = interference_plan(weights, 262144, discard=1e-8)
circuits = [g.circuit(g.phases(model.energies, np.pi / 4)) for g in plan.groups]
```

`plan.estimate(zero_hits)` returns the unclipped probability. Pair circuits
use one wire. Three-mode circuits use two wires and two entangling gates.
Use `register_interference_scan` with the plan's squared range and discard allowance
for independent measurements at each node. If the model has a single
nonzero weight the signal is constant and the plan can be empty.

Alternatively call `shared_ramsey(energies, node_weights, coefficients, shots)`
for each temperature. Pass the corresponding temperature slice of
`momentum_rule(...).coefficients`. Run `ramsey_circuit` once per phase setting
and time with that plan's counts, plus phase-zero and phase-pi references
for each time. Use `calibrated_changes` with both plans. This computes the
ranges **after** combining the coefficients of shared trials. It assumes
a common affine response across signal settings and temperatures per time.
Check that assumption independently. An unresolved positive contrast gives
an unscored column.

`python eels_ramsey.py`, run from the examples folder, does this for the
ladder above. The 15-mode reduction gives 105 mode pairs per temperature,
so 105 pairs × 2 phases × 2 times × 2 temperatures plus 6 references is 846
one-qubit settings. It prints the classical cost (six filtered 225 × 225
probes, then the projection) and compares the result with the reduced model
and with the full ladder. The interval covers shot noise and readout
calibration. It does not cover truncation of the projection, which the
example reports separately and which grows if the loss filter or the number
of blocks is reduced.

For a separate calibration at each temperature, use the same pulse
sequence at both lags. The optional `focus` and `fraction` parameters of
`shared_ramsey` devote part of the shot allocation to a chosen grid index.
For phase cycling, plan **half** the signal shots and run every entry twice
with the same count, once at its angle and once at that angle plus π.
`ramsey_circuit(angle, native_basis=True)` uses SX, RZ(π + angle), SX.

```python
from quscope.eels.experimental import local_changes, ramsey_audit
# hits and shifted each contain a [pair,time] array per temperature.
# refs contains two rows with the zero- and pi-phase counts.
margins = [
    ramsey_audit(p, times, hits[b], shifted[b], refs[b], nref,
                 cutoff=None, alpha=0.005)
    for b, p in enumerate(plans)
]
if np.all(np.asarray(margins) >= 0):
    difference, low, high = local_changes(
        *plans, *hits, refs, nref, shifted_hits=shifted
    )
```

Here `nref` gives the shot counts for phases zero and π. With `cutoff=None`
the audit checks the pair sum and a two-sided bound on the folded contrast
at each lag. A negative or missing margin calls for withholding the scan.
A passing audit cannot rule out all phase-dependent errors. The confidence
interval assumes independent shots and a common affine response within each
temperature, including the reference circuits. Numerical error, if known,
can be included via `tolerance`. These checks do not certify a device.

This is a hybrid benchmark. Forming the reduced matrix still uses
occupation-space operators with D² entries. The small projected matrix
is diagonalized classically. The circuit does not require the eigenstates
of the original Hamiltonian. All three readouts also admit inexpensive
classical evaluation. Validate projection order, weight and device sensitivity
before assigning physical meaning to a small change.

### Separating changes in line energy and weight

For two adjacent calibration points with known, corresponding line energies,
`transport_returns` estimates nonnegative line weights from complex probe
returns. It uses the shot counts as least-squares weights, normalizes the
fitted amplitudes and interpolates energies and probabilities on the path.
Keep the same label convention across crossings. The function rejects
extrapolation. The time grid includes zero. Fitting uses positive lags.

```python
import numpy as np
from quscope.eels.experimental import line_returns, split_return_change, transport_returns

energy = np.array([[6.4, 7.7], [6.6, 7.4]])
times_fs = np.arange(16, dtype=float)
records = line_returns(energy, [[.65, .35], [.25, .75]], times_fs, 7.0)
fit = transport_returns([0, 2], energy, records, times_fs, [1],
                        reference_ev=7.0, shots=4096)
energy_part, weight_part = split_return_change(
    energy, fit.anchor_weights, times_fs, 7.0
)
np.testing.assert_allclose(energy_part + weight_part, records[1] - records[0],
                           atol=1e-12)
```

The two contributions average the two possible orders of changing the
energies and weights. They can interfere and their squared norms need not
add to the total. Near degeneracies the decomposition depends on how the
lines are paired. The estimator processes quantum time records classically.
Its output is conditional on the supplied energies and line correspondence.

## Reports that combine the checks

`quscope.eels.experimental.workflows` adds no statistical method. Each function
calls the routines above, returns their objects unchanged, and records the
conditions under which the result may be read. The names are exported from
`quscope.eels.experimental`.

A `Provenance` record holds the units of momentum, energy and time, the
spectral support, the sector, where the probe weights came from, which points
were measured and which inferred, the error sources an interval covers and
those it does not, shot and circuit counts, the backend and the outcome of each
control. Its `response` field is either `"signed local-kick response"` or
`"nonnegative spectral measure"`. The first can be negative and is not a
probability, so the band-weight report refuses it.

### Occupancy, visibility and resolution in one report

```python
from quscope.eels.experimental import Broadening, SectorTrace, visibility_report

report = visibility_report(
    (0, 260), [195], 24, [probe_counts, alternate_counts],
    trace=SectorTrace(trace_counts, dimension=2, complete=True),
)
print(report.visibility, report.absence, report.levels, report.heralds)
```

The three answers stay in separate fields. `occupancy` and `levels` come from
the trace, `visibility` from the probes, and `resolution` from an optional
`Broadening(fine, coarse, separation)`. Two rules are enforced:

- A band is reported absent only from a trace marked complete, taken on the
  uniform state of the whole sector, with a bound below one level. Dark probes
  alone give `"unresolved"`. A trace built by summing a measured loss spectrum
  is never accepted as complete, because momenta that were not probed and
  levels dark to every probe are missing from the sum.
- Failed heralds stay in every total. `heralds` lists failed and total trials
  per record.

`resolution.broadening` is `"computational"` when the coarse profile is the
fine record refiltered and `"second acquisition"` when `coarse_counts` is
supplied. The second carries its own shot noise and device state.

### Recording and replaying a scan

Wrap any `acquire` callback in a `ScanLog` and pass the log to `AdaptiveScan.run`
or `guarded_scan`. `log.save(path)` writes the requests and the returned
records, and `ScanLog.load(path)` or `log.replay()` returns them in order
without a backend. A replay raises if the scan asks for anything other than
what was recorded, so a reprocessing run cannot take a different path through
the data unnoticed. Discovery, validation and calibration records remain
separate calls.

```python
from quscope.eels.experimental import ScanLog, guarded_scan, scan_outcome

log = ScanLog(acquire)
result = guarded_scan(log, shifts_ev, 4, [0, 3, 8], dt_fs, shots=65536, discovery_shots=16384)
log.save("scan.npz")
outcome = scan_outcome(result.audit, dynamics_audit)
print(outcome.cause, outcome.verdicts)
```

`scan_outcome` takes the scan's `ReuseAudit` and any number of controls, each
a boolean or the result of `audit_dynamics`, `audit_placements`,
`response_witnesses` or `audit_response_residuals`. Its `cause` is one of:

- `"hardware control failed"`: a control did not pass, so nothing is attributed.
- `"shift fit rejected"`: the rank-one shift was rejected and every supplied
  control passed.
- `"unresolved"`: the shift was not rejected, which does not validate it, or it
  was rejected with no control to separate the device from the specimen.

`check_summary(audit)` reduces one of those four audits to `"control failed"`,
`"supported"` or `"unresolved"` and keeps the original label in `outcome`.
An error that follows every transformation of the Hamiltonian passes these
controls and looks like a genuine shift.

`python examples/eels_scan_replay.py` runs a fixed schedule, the adaptive
schedule and a direct scan of nine shifts at 18 records each, replays them
from disk, and then applies the guarded scan. In this model, which is an exact
rank-one shift, the relative map errors are 1.3%, 2.1% and 6.1%: both shared
scans beat the direct one, and the adaptive schedule does not beat the fixed
one. Changing the partner coupling at one checked momentum gives
`beyond_shift` there and `"shift fit rejected"`.

### A temperature change with its controls

```python
from quscope.eels.experimental import thermal_change_report

report = thermal_change_report(
    hits, shots, window=(0.45, 4.45), normalization="unit weight per temperature",
    same_temperature=repeat_hits,
    histograms=((calibration_warm, calibration_cold), (test_warm, test_cold)),
    angles=phi, margin=16, cell=cell_width,
)
print(report.status, report.displacement, report.gap)
```

`hits` is the `[2, times]` table of `audit_broadening`, reference temperature
first. The report stores the energy window, the normalization and the range of
rigid shifts the histogram control allows, plus or minus `margin` cells.
`same_temperature` is a pair of independent runs at one temperature. If they
differ, the status is `"control failed"`. The histogram control fits a shift
witness on the calibration pair and scores it on the test pair in both
directions. `gap_radius` is the uncertainty of that score and is yours to
supply: the default of zero is right only for exact histograms. The remaining
statuses are `"no resolved change"`, `"change resolved, controls incomplete"`,
`"change beyond a displacement in range"` and `"change resolved, displacement
not excluded"`. None of them identifies a mechanism. Cropping after a shift, a
temperature-dependent width and drift all change a cropped return.

### Directional examples

Three scripts cover the directional modules and keep two kinds of result apart.

| Script | Kind | What it shows |
|---|---|---|
| `examples/eels_directional.py` | Hamiltonian-generated dynamics | Hubbard square: −0.422 at flux π/2, +0.422 at −π/2, unresolved at zero flux. Biased four-site ring: a bias-odd signal of ∓0.126 at q = (π, π/2) that also reverses with the flux. |
| `examples/eels_kagome.py` | Hamiltonian-generated dynamics, then a labelled illustrative embedding | Kagome star: every band area reverses with the flux. Doubling the broadening from 0.16 to 0.32 keeps 82% and 78% of the area in the band from 0.9 to 1.1 (q = 0.4 and 1.2) and 56% and 57% in the band from 1.4 to 1.8. The strip plan and the band-area routine agree at +0.00744, and a randomized estimate from 16 million sampled shots gives +0.00713 ± 0.00083. |
| `examples/eels_hall_surface.py` | Optical-input prediction | Magnetized face from two optical conductivities: all 31 signs resolved from one setting of 20,000 shots, equal to direct boundary matching, and reversed with the magnetization. |

The kagome columns are exact statevector occupations, and the quoted radius is
what ideal shots would give. The last step of that script feeds the cluster
response into the surface-loss formula with a screening scale chosen by hand.
A 12-site response is not a bulk tensor, so that step fixes no energy scale and
no cross section.

## Core-loss edges from a hydrogenic model

This part is classical. `core_loss_edge` and `partial_cross_section` in
`quscope.eels.experimental` give K and L ionization edges of an isolated atom
from hydrogenic generalized oscillator strengths, following the SIGMAK3 and
SIGMAL3 programs in Egerton, *Electron Energy-Loss Spectroscopy in the Electron
Microscope*, 3rd ed., Appendix B. Use them for edge shapes, for the dependence
on voltage and collection angle, and for elemental quantification.

```python
import numpy as np
from quscope.eels.experimental import core_loss_edge, partial_cross_section

energy = np.linspace(250, 600, 351)
carbon = core_loss_edge(6, "K", energy, edge_ev=284, voltage=200e3, collection_mrad=10)
sigma = partial_cross_section(6, "K", 100, edge_ev=284, voltage=200e3, collection_mrad=10)
silicon = partial_cross_section(14, "L", 100)  # tabulated L3 threshold, 99 eV
```

The edge is dσ/dE in barn per eV on the supplied grid and is zero below
threshold. The partial cross section integrates it from threshold over the
window, in barn per atom. Supply the K threshold yourself. L edges cover Z = 13
to 36 (Al to Kr) and default to the tabulated L3 threshold. The integral over
scattering angle runs from the minimum momentum transfer to the collection
semi-angle with relativistic kinematics.

| Edge, 100 eV window | 200 kV, 10 mrad | 200 kV, 30 mrad | 80 kV, 10 mrad |
|---|---:|---:|---:|
| C K (284 eV) | 5,135 | 6,879 | 6,496 |
| N K (401 eV) | 2,514 | 3,556 | 2,959 |
| O K (532 eV) | 1,370 | 2,038 | 1,495 |
| Si L (99 eV) | 74,873 | 83,112 | 111,404 |
| Fe L (710 eV) | 1,998 | 2,980 | 2,001 |

Values are in barn per atom. For two elements measured with the same window and
collection angle, the ratio of areal densities is the ratio of
background-subtracted edge integrals divided by the ratio of these cross sections.

`hydrogenic_gos(z, shell, energy_ev, qa0_squared)` returns df/dE per eV for
(q a₀)² values. The K shell uses a screened charge Z − 0.5 and counts
both 1s electrons. The L shell uses Z − 4.15 with Egerton's empirical
correction and tables, so it is not a pure hydrogenic quantity. For Z = 18 to 28
that correction is switched off within 20 eV of L3, as in SIGMAL3. One deliberate
difference: SIGMAK3 holds the continuum wavenumber at 0.1 near the hydrogenic
threshold Zs²R, while this code uses the exact limit there. The K result
differs by a few percent within about 1% of that energy.

The model describes an isolated atom with a parallel beam and single scattering.
It has no near-edge fine structure or white lines, no M or higher shells, and
no correction for beam convergence, plural scattering or channeling. Compare
with tabulated or measured cross sections before relying on it for absolute
quantification. The tests check the hydrogen photoionization limits and compare
the oscillator strengths with an independent implementation.
