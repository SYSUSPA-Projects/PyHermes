Build an SFCField
=================

``SFCProjection`` is the reusable first stage of every PyHermes workflow. It
projects particle positions and optional per-particle amplitudes onto the
scaling-function basis and returns an ``SFCField``.

The :doc:`complete SFC projection notebook </notebooks/sfc_projection>`
extends the Quick Start with number and mass fields, resolution comparisons,
redshift-space coordinates, random fields, and reusable outputs.

Minimal YAML
------------

The public example uses a single-file Quijote halo catalogue. A fresh run
downloads and caches it automatically:

.. code-block:: yaml

   SFCProjection:
      fin:
         path: https://pyhermes.astroslacker.com/downloads/group_tab_004.0
         format: fof
         download:
            cache_path: ./data/quijote_halos/8000/groups_004/group_tab_004.0
            sha256: 4a1c6ca4f6747a70e9e552685226ecf5d678c6c97551e2caa7cc3883502eac85
         catalog_weight_key: null
         field_value_key: null
      box_size: 1000
      J: 8
      wavelet_mode: db2
      wavelet_level: 10
      phi_resolution: 1024
      weight_normalization: catalog
      threads: 2
      save_particle_data: true
      particle_data_path: ./output/quijote8000_snap004_particles.npz
      fout_path: ./output/quijote8000_snap004_sfc.pkl

Run it from ``examples/``:

.. code-block:: bash

   python scripts/run_sfc_projection.py configs/param_sfc_projection.yaml

or from Python:

.. code-block:: python

   from pyhermes.base.sfc_projection import SFCProjection
   from pyhermes.param.parambase import read_param

   params = read_param(config_path="./configs/param_sfc_projection.yaml")
   field = SFCProjection(params).run()

In-memory catalogues
--------------------

File readers are optional. The same task accepts arrays directly:

.. code-block:: python

   task = SFCProjection()
   task.particle_pos = positions       # shape (N, 3)
   task.catalog_weight = completeness # shape (N,), optional
   task.field_value = mass            # shape (N,), optional
   task.box_size = 1000.0
   task.J = 8
   task.weight_normalization = "catalog"
   task.threads = 8
   task.fout_path = "./output/mass_sfc.pkl"
   mass_field = task.run()

Scalar weights and values are broadcast to all particles. Arrays must be
finite and have one entry per position.

Projection threads and MPI
--------------------------

Supply finite coordinates in the half-open box ``[0, box_size)``. For
periodic positions, wrap with ``positions % box_size`` before projecting.
Choose a power-of-two MPI rank count with at least ``phi_support - 1``
x cells per rank and set ``NUMBA_NUM_THREADS`` at least as high as the
requested ``threads`` per rank.

``threads: 1`` uses the serial painter. With more threads a rank assigns
disjoint output tiles along x to workers. A particle touching two tiles is
indexed in both, and each tile updates only its own cells in catalogue order.
The row index uses at most two integers per particle. There is no per-thread
copy of the coefficient grid. Grids too narrow to split use the serial
painter. Changing the number of MPI ranks can change the summation order
when adding slab overlaps, and hence the last few floating-point digits.

The MPI partition and stencil use the same double-precision cell calculation.
This keeps particles immediately below a slab or box boundary in the correct
slab. MPI transfers and new particle companion files preserve the input
coordinate dtype. An older companion rounded to single precision may need
to be regenerated from the original double-precision input for a matching
particle-centred repaint.

The first call can include Numba compilation. Warm up with matching position
and weight types before timing repeated projections.

Keeping snapshot order
----------------------

By default the projector keeps the supplied row order. Reading a snapshot
sequentially already preserves that order. When drawing a subset, sort
the selected row numbers before gathering positions, weights and marks.

.. code-block:: python

   import numpy as np
   from pyhermes.base import SFCProjection

   rng = np.random.default_rng(42)
   rows = np.sort(rng.choice(len(positions), size=1000, replace=False))
   task = SFCProjection()
   task.threads = 4
   task.particle_pos = positions[rows]
   task.field_value = mass[rows]
   field = task.run(save_result=False)

For an already shuffled sample, supply the original row number of each
current particle. For example, if the current rows came from snapshot
rows ``[42, 5, 19]``, the projector restores the order ``[5, 19, 42]``.

.. code-block:: python

   task = SFCProjection()
   task.threads = 4
   task.prepare_input_fields(particle_pos=shuffled_positions,
                             catalog_weight=shuffled_weights,
                             field_value=shuffled_mass,
                             snapshot_index=original_rows)
   field = task.run(save_result=False)

Use a one-dimensional non-negative integer array of length N. Indices can
have gaps. Equal indices retain their relative order. A prepared task stores
the aligned arrays and consumes the index once. The caller's arrays remain
unchanged. For MPI, supply large in-memory arrays on rank zero during
preparation and call the task methods on every rank.

For file input, set ``fin.snapshot_index_key`` to the integer field returned
by the reader. For example, a NumPy archive with arrays ``pos``, ``row``
and ``mass`` can use the following configuration.

.. code-block:: yaml

   SFCProjection:
      fin:
         path: ./sample.npz
         format: npz
         snapshot_index_key: row
         field_value_key: mass
      threads: 4

For a multi-file snapshot, use global row numbers across the files.
Coordinates and ordinary particle IDs do not specify the original order.
If the mapping is unavailable, leave the option unset. The projection
still works. Restoring order can improve locality if the source already
had spatial structure. Sorting and copying shuffled arrays costs time and
memory, and changing summation order can change the last few digits.
Already ordered indices skip the sort. Saved companions and file-based
particle readback follow the same row order as the projection.

Catalogue weights and field values
----------------------------------

The projected amplitude is the product
``catalog_weight * field_value``. The two inputs have different meanings:

``catalog_weight``
   Selection, completeness, optimal, or other catalogue weight.

``field_value``
   The physical or statistical value carried by a particle, such as mass, a
   velocity component, or a mark.

For file readers, ``fin.catalog_weight_key`` and ``fin.field_value_key`` select
named or indexed arrays exposed by the reader. With no keys, both factors are
one.

Normalisation
-------------

``weight_normalization`` controls the projection denominator:

.. list-table::
   :header-rows: 1
   :widths: 19 38 43

   * - Mode
     - Denominator
     - Typical use
   * - ``raw``
     - 1
     - Raw counts or extensive physical fields
   * - ``catalog``
     - ``sum(catalog_weight)``
     - Number fields and weighted means; task default
   * - ``field``
     - ``sum(catalog_weight * field_value)``
     - Unit-integral marked or physical field

The output metadata records the raw sums, the selected normalisation, and the
resulting ``field_integral``. A catalogue field may later be converted without
reprojecting particles:

.. code-block:: python

   raw_field = field.switch_weight_normalization("raw")
   unit_field = field.to_unit_weight()

Choose J from the resolved scale
--------------------------------

For a box of side ``box_size``, the nominal MRA spacing is
``box_size / 2**J``. In a :math:`1000\,h^{-1}\mathrm{Mpc}` box:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - ``J``
     - Nominal spacing
     - Practical interpretation
   * - 7
     - 7.8125 Mpc/h
     - Large-scale or inexpensive diagnostic field
   * - 8
     - 3.90625 Mpc/h
     - Default scale for the paper's main examples
   * - 9
     - 1.953125 Mpc/h
     - Finer small-scale recovery at substantially higher memory cost

Use at least two resolutions for a statistic near the grid scale. More
coefficients are useful only if the catalogue sampling can support them.

.. figure:: ../../_static/paper/sfc_field_reconstructed_density_j7_j8_j9_halo_binned.png
   :width: 78%
   :align: center

   The reconstructed density converges toward finer structure as ``J``
   increases. The comparison is a resolution diagnostic, not a colour-map
   contest.

Load and inspect a field
------------------------

.. code-block:: python

   from pyhermes.io import SFCField

   D = SFCField(
       data_path="./output/quijote8000_snap004_sfc.pkl",
       threads=8,
   )
   print(D.epsilon.shape)
   print(D.J, D.box_size, D.wavelet_mode)
   print(D.field_integral, D.weight_normalization)

Evaluate the reconstructed continuous field at arbitrary positions:

.. code-block:: python

   density = D.field_density_at_pos(
       sample_positions,
       value_unit="physical",
   )

``value_unit="physical"`` reports density per physical box volume;
``"grid"`` reports density per MRA-grid volume. ``"auto"`` selects physical
units for catalogue fields and grid units for derived fields.

Particle data for particle-centred tasks
----------------------------------------

``Corr_3PCF(center="particle")`` and
``Corr_3PCF_Multipole(summation_method="particle")`` need the primary particle
positions and weights. ``save_particle_data: true`` writes a companion NPZ containing
``pos``, ``catalog_weight``, and ``field_value``. The SFC metadata stores its
path so ``get_particle_data()`` can recover the catalogue later.

If the original reader path remains accessible, PyHermes can reread it instead.
Saving the compact companion file is usually more portable for server runs.

MPI behaviour
-------------

In a distributed projection, rank 0 reads the catalogue, partitions particles
into x slabs, sends each slab to one rank, and gathers the projected slabs.
The current projection implementation requires the MPI rank count to be a
power of two. ``threads`` applies within every rank.

Public tutorial
---------------

The :doc:`rendered notebook </notebooks/sfc_projection>` begins after the
Quick Start and keeps the projection layer in view: configuration-driven and
in-memory input, number and mass fields, reconstructed J=7/J=8/J=9 fields
compared with direct halo binning, redshift-space coordinates, a matching
random field, and compact companion particle datasets. It runs entirely from
the public catalogue used by the Quick Start and writes the reusable products
needed by the later example notebooks.

Catalogue formats and conversion are covered separately in
:doc:`the Particle I/O notebook </notebooks/particle_io>` and
:doc:`../particle_io`. The
``examples/scripts/prepare_sfc_fields.py`` helper produces the same field set
for non-interactive or batch workflows, so it does not need to be run after
the notebook.
