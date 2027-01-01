Release notes and migration
===========================

Version 1.2.2 (2027-01-01)
--------------------------

Faster isotropic 3PCF multipoles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Existing ``Corr_3PCF_Multipole`` tasks use the faster window calculation
automatically when the source FFT has double precision and
``cache_multipole_fields=False`` (the default). Both grid and particle
summation benefit. Single-precision source FFTs and runs with disk
caching of multipole fields retain the dense calculation. Existing SFC
fields and valid measurements can be reused.

For each arm and degree :math:`\ell`, the task tabulates the radial
transfer once per squared lattice radius and reuses it across orders
:math:`m`. It evaluates the harmonic window in one octant, reflects the
window and multiplies each Fourier coefficient at its own grid point.
This preserves all eight alias contributions and avoids a full complex
window array. The radial table holds :math:`3N^2+1` double-precision
values for a grid of side :math:`N=2^J`. It takes about 1.5 MiB per arm
at :math:`J=8` and 6 MiB at :math:`J=9`.

Matching built-in Gaussian or spherical top-hat kernels at the second
and third vertices can also be reused during input preparation. Each
field retains its own convolution and normalization. The
:doc:`multipole guide </get_start/corr_3pcf_multipole/corr_3pcf_multipole>`
describes the supported profiles. The radial integration, estimator
normalizations and public settings are unchanged.

Thin-shell benchmarks
~~~~~~~~~~~~~~~~~~~~~

We compared 1.2.1 with the thin-shell and endpoint optimizations in
commit ``36858c1``, before extending the same approach to other radial
profiles. The input was the Quijote fiducial 8000 halo catalogue at
redshift zero (406,728 equal-weight haloes). We used ``db2``, thin shells
at :math:`(20,40)\,h^{-1}\mathrm{Mpc}` and spherical top hats of radius
:math:`5\,h^{-1}\mathrm{Mpc}` at the endpoints. The central vertex had
no extra smoothing.

**Main loop, Figure 18 configurations.** Each measurement used 96 physical
CPU cores, with 24 MPI ranks and four threads per rank at :math:`J=8`
and 12 ranks and eight threads at :math:`J=9`. The hybrid grid method
used an RTX 4090 for the final summation. Each version ran once at each
point, with the two versions on the same node for each comparison.

.. figure:: _static/paper/PyHermes_1.2.2_Fig18.png
   :alt: Figure 18. Main-loop time and peak host memory for three 3PCF methods. The upper grey bars show v1.2.1 and the lower teal bars show the v1.2.2 optimizations.
   :width: 100%

   Each pair compares v1.2.1 (upper grey bar) with the v1.2.2
   optimizations (lower teal bar, commit ``36858c1``). Hatching marks
   time spent on the final summation in the left panel.
   Speedups relative to the 1.2.1 rerun range from 1.64 to 1.94 for
   grid CPU, 1.43 to 1.88 for grid CPU with GPU summation, and 3.64 to
   5.47 for particle CPU. Timing excludes setup and I/O. Slurm batch
   MaxRSS measures host memory and excludes GPU memory.

The largest absolute change in a multipole coefficient across the 15
matched comparisons was :math:`1.91\times10^{-17}`. Each comparison
uses the same summation method and grid resolution in both versions.

**End to end, Figure 20 configuration.** For :math:`J=8` and
:math:`\ell=0,\ldots,7`, we used eight MPI ranks with eight threads
each. The table gives medians of three runs per version, including
startup, reading the inputs, preparation, measurement and output.
Speedups are ratios of the medians. Warm-up and queue time are excluded.

.. list-table::
   :header-rows: 1

   * - Summation
     - 1.2.1
     - Optimized
     - Speedup
   * - Grid CPU
     - 90.07 s
     - 64.76 s
     - 1.39×
   * - Grid CPU + GPU
     - 62.33 s
     - 38.06 s
     - 1.64×
   * - Particle CPU
     - 54.41 s
     - 27.53 s
     - 1.98×

These timings depend on hardware, workload and execution layout.
For broad radial profiles, preparing and checking the Hankel tables
can still account for much of the total runtime.

Version 1.2.1 (2026-12-29)
--------------------------

PyHermes 1.2.1 speeds up two stages of a catalogue measurement. It
parallelizes the projection of particles onto the scaling-function grid
and reduces the cost of passing arrays and fields to tasks on a single
MPI rank. The estimators and their default settings are unchanged.

Using the faster path
~~~~~~~~~~~~~~~~~~~~~

Set ``threads`` on ``SFCProjection`` to the number of CPU cores available
to each rank. For example, with 16 cores allocated to one process and
a NumPy array ``positions`` of shape ``(N, 3)`` in a periodic box of
side 1000, use

.. code-block:: python

   from pyhermes.base import SFCProjection

   task = SFCProjection({"SFCProjection": {
       "particle_pos": positions,
       "box_size": 1000.0,
       "J": 8,
       "threads": 16,
   }})
   field = task.run(save_result=False)

The default of one thread keeps the serial projection. With multiple
threads, each worker writes to its own region of the grid. Contributions
to a given cell retain catalogue order. Workers share the grid, so the
memory cost of the grid does not multiply with the thread count.
If you set ``NUMBA_NUM_THREADS``, allow at least the requested number of
threads per rank. See the :doc:`projection guide </get_start/sfc_projection/sfc_projection>`
for MPI sizing and tips on preserving file order when subsampling.

On a single rank, including an installation without MPI, constructors
now copy inputs locally. This removes the serialization and broadcast
of task parameters. Passing the same field to two vertices in one task
makes one independent copy. Large contiguous arrays and coefficient
grids can use multiple threads for this copy. Editing the original arrays
does not change the task's inputs. Multi-rank jobs still distribute
task parameters from rank zero.

When you pass a NumPy array as ``particle_pos`` or a field as ``sfc_field``,
the parameter reader may log a ``Type mismatch`` warning. It compares the
object with the type of the default placeholder. Both inputs are supported.
Check the array shape and confirm the particle count in the task log.

Performance on the Figure 19 samples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We repeated the isotropic two-point measurement on the four Quijote
dark-matter samples used in Figure 19 of the
`HERMES paper <https://arxiv.org/abs/2607.23494>`_. We reconstructed the
task settings from the original benchmark configuration. Both versions
ran on the same 16 physical cores of an AMD EPYC 9754 with one MPI rank.
The table shows the results for **100 million particles**.

.. list-table::
   :header-rows: 1

   * - Resolution
     - 1.2.0
     - 1.2.1
     - Paired speedup
   * - J = 8
     - 21.30 s
     - 5.26 s
     - 4.20×
   * - J = 9
     - 28.53 s
     - 7.44 s
     - 3.83×

.. figure:: _static/paper/PyHermes_1.2.1_Fig19.png
   :alt: Identical two-point functions and shorter runtimes with PyHermes 1.2.1. The right panel also shows published timings for pycorr and TreeCorr.
   :width: 100%

   The left panels show the correlation functions at two sample sizes.
   At each resolution the curves for both versions coincide. In the
   right panel, dashed lines with squares show 1.2.0 and solid lines
   with filled circles show 1.2.1. The orange and green curves reproduce
   the pycorr/Corrfunc and TreeCorr timings from Figure 19. Only the
   two PyHermes versions were timed together in this rerun.

For each PyHermes measurement we passed particle positions and the projected
field through the usual task dictionaries. We used ``db2`` and the
spectral two-point estimator with one shared forward FFT for 31 thick
shells from 5 to 150 h⁻¹ Mpc. All 1,488 correlation values across the
48 runs matched the Figure 19 reference data exactly.

Each PyHermes run started in a fresh process. Timing includes task construction,
projection and correlation, excluding warm-up and file I/O. Times are
medians of three runs per version. Speedups are medians of the three
within-pair time ratios, so they can differ from ratios of the displayed
times. The gains include both optimizations and depend on catalogue
order, resolution and hardware.

Upgrading from 1.2.0
~~~~~~~~~~~~~~~~~~~~

* **Task configuration.** Existing constructor calls and YAML keys still
  work. Single-rank constructors leave the supplied dictionary unchanged.
  To inspect the configuration with defaults applied, read
  ``task.task_params`` after construction.
* **Periodic coordinates.** Projection checks the box bounds before
  writing the grid. For a periodic catalogue with a zero origin, wrap
  out-of-range coordinates with ``positions % box_size`` so each
  coordinate lies in ``[0, box_size)``. Each MPI slab must span at least
  ``phi_support - 1`` cells along x. If it is narrower, reduce the
  number of ranks to a suitable power of two.
* **Particle positions.** MPI slab assignment now uses the same
  double-precision cell calculation as the projection stencil. MPI
  transfers and newly saved particle companion files preserve the
  coordinate dtype received by the projector. A companion storing
  double-precision positions can therefore be larger.
* **Existing results.** Threading alone does not require rerunning
  valid measurements. Older companions remain readable. If an older
  companion rounded positions that matter to a particle-centred
  calculation, regenerate it from the original catalogue. If earlier
  MPI runs may have assigned particles near slab boundaries incorrectly,
  repeat those projections and their dependent measurements.

Version 1.2.0 (2026-10-20)
--------------------------

Version 1.2.0 was released on 2026-10-20. This page collects the changes since 1.1.0,
including the 2PCF optimizations, angular-3PCF reuse, Gamma correction and
particle multipoles. See :doc:`install` for installation options. Keep the
installed code and examples on the same version or commit, and retain the
commit for reproducible source measurements.

2PCF: one optional execution strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The recommended opt-in configuration is ``pair_reduction: spectral``,
``reuse_input_fields: true``, ``spectral_window: auto`` and
``spectral_fft: shared``, with ``memory_strategy: speed``.
``auto`` shares exact radial grouping for built-in isotropic windows and
bounded factor tables/batches for grid-axis axial windows and Cartesian cubic
windows. Finite shells retain common-boundary evaluation. Unsupported windows
keep their applicable fallback; custom callables remain authoritative.

Defaults remain convolution, independent preparation, materialized windows and
per-rank FFT preparation. Constructor/run interfaces and result shapes are
unchanged. Every alias keeps its scaling weight within the original fold;
there is no interpolation or new scientific approximation. These optimizations
do not themselves require recomputing an existing valid 2PCF result. Choose
timing boundaries deliberately: the main loop excludes the initial FFT/power
setup, while preprojected-field task total includes input IO and preparation.
See :doc:`get_start/corr_2pcf/optimization` for options, memory limits and
verified measurements.

2PCF: direct field-pair evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``SFCField.pair_with(other)`` prepares a reusable local pair of real fields on
the same MRA grid and basis, and
``pair.evaluate(windows)`` evaluates its windowed coefficient-array means in
input order. It shares the existing spectral reducer and automatic window
strategies. The caller supplies estimator normalization; the uniform-reference
correlation divides a contrast-field pair mean by ``rho**2``. Use a ``with``
block to release the retained powers, and keep input arrays unchanged until
the context closes. Complex-response windows preserve phase through the
existing convolution fallback.

This local interface adds no task setting and changes no ``Corr_2PCF`` default,
estimator or result format. It performs no MPI world collectives; distributed
sampling and shared MPI FFT preparation remain responsibilities of the task.
See :ref:`corr2pcf-local-pair-evaluation` and Section 2 of the
:doc:`2PCF notebook <notebooks/corr2pcf>` for usage and timing boundaries.

Standard angular 3PCF: internal reuse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Corr_3PCF`` reuses box-random contrast fields within one product and the exact
local 2PCF backend for lower-order pair series. It adds no user option and
preserves centres, per-rank seeds, rotation counts, interpolation and weights.
Root-only pair work uses local communication. Existing valid angular results
remain usable; finite Monte Carlo samples can change when the MPI rank count
changes, independently of this optimization.

Triplet-only DDD and Q are different workloads: Q additionally needs connected
products and pair postprocessing. Long Monte Carlo loops can gain little from
faster preparation/pair work. See :doc:`get_start/corr_3pcf/corr_3pcf` and
:doc:`benchmark` for measured timing and memory boundaries.

Examples and retained results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The 2PCF notebook computes isotropic, full 46-by-51 ring and Gaussian-ring
curves locally with one process and eight CPU threads, using the projected
example fields. It demonstrates both direct convolution and local Parseval
evaluation. The tracked 2PCF YAML files opt into automatic spectral strategies.

The 3PCF notebook runs particle multipoles directly on the example catalogue,
compares saved Gamma multipoles, and includes CPU/GPU performance plotting.
Examples use the shared task drivers and YAML configurations; redundant
standalone demos and plotting scripts have been removed. Saved ``zeta_l``
reconstructs the angular curve without an additional ``2*ell+1`` multiplier.
See :doc:`benchmark` for measurements and timing/memory definitions.

Migration from 1.1.0
--------------------

Gamma correction
~~~~~~~~~~~~~~~~

Recompute affected Gamma three-point multipole measurements from 1.1.0 using
1.2.0. The corrected implementation zero-extends compact basis samples and
retains the complete positive/negative displacement overlap table. Existing
SFC catalogue projections can be reused; this numerical correction does not
change 2PCFs or the direct-angular Monte Carlo 3PCF estimator.

Optimization and particle input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CPU Gamma contraction reuses exact signed stencils and workspace; harmonic
arms reuse a source FFT. Retained spectra increase memory, and source arrays
must remain immutable during their context lifetime. Timing improvements are
workload-specific.

The experimental particle option uses the existing multipole task with
``summation_method: particle`` and ``summation_backend: cpu``. It requires
an unfiltered first vertex and retrievable particle data. Endpoint smoothing
remains available. Three-vertex smoothing requires Gamma summation. Defaults
remain ``gamma/gpu`` for compatibility; CPU-only users must select ``cpu``.

Saved ``zeta_l`` reconstructs the angular curve as the sum of its coefficients
times Legendre polynomials, with no additional ``2*ell+1`` multiplier.

See the :doc:`multipole task guide <get_start/corr_3pcf_multipole/corr_3pcf_multipole>`
for runnable examples. Documentation builds render saved notebook outputs;
they do not execute heavy scientific jobs.
