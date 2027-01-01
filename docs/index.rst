PyHermes
========

**PyHermes** is the Python implementation of **Hermes**, an in situ
multiresolution framework for cosmic statistics. A particle catalogue is
projected once into a reusable scaling-function-coefficient field
(``SFCField``). Smoothing, binning, multipole projection, and differential
operations are then expressed as windows acting on that field.

This field--window language supports count-in-cell statistics, isotropic and
anisotropic 2PCFs, standard and multipole 3PCFs, marked and weighted
statistics, and derived physical fields such as velocity divergence,
Newtonian potential, and acceleration.

**Project links:** `GitHub repository
<https://github.com/SYSUSPA-Projects/PyHermes>`_ |
`Issue tracker <https://github.com/SYSUSPA-Projects/PyHermes/issues>`_ |
`PyPI package <https://pypi.org/project/pyhermes-cosmo/>`_ |
`Hermes paper <https://arxiv.org/abs/2607.23494>`_ |
`Tutorial notebooks
<https://github.com/SYSUSPA-Projects/PyHermes/tree/main/examples/notebooks>`_

This documentation covers **1.2.2**, released on 2027-01-01. See
:doc:`release_notes` for the 3PCF multipole benchmarks and earlier migration notes.

.. figure:: _static/paper/PyHermes-Workflow.png
   :width: 96%
   :align: center
   :alt: Catalogue, window, MRA field, and task layers in PyHermes

   The four-layer PyHermes workflow used in the Hermes paper. Catalogue data
   and window operators meet in the MRA layer; task objects assemble the
   resulting filtered fields into statistics or physical diagnostics.

The shortest route through the documentation is:

1. :doc:`intro` for the algorithm and its scope.
2. :doc:`install` and :doc:`get_start/quick_start` for a first run.
3. :doc:`get_start/particle_io` when adapting your own catalogue.
4. :doc:`get_start/sfc_projection/sfc_projection` and
   :doc:`get_start/window/window` for the two reusable core objects.
5. Choose an application path: physical fields, Counting, 2PCF, standard
   3PCF, or 3PCF multipoles.

The public `examples directory
<https://github.com/SYSUSPA-Projects/PyHermes/tree/main/examples>`_ is the
executable companion to this guide. Its notebooks are tutorials; its scripts
and YAML files are production-shaped starting points.

The :doc:`notebook gallery <notebooks/index>` renders those same tracked
notebooks directly in this site, including their saved figures and outputs.

.. toctree::
   :maxdepth: 2
   :caption: Start here

   intro
   install
   get_start/quick_start
   get_start/particle_io
   get_start/get_start

.. toctree::
   :maxdepth: 2
   :caption: Field--window concepts

   math
   get_start/sfc_projection/sfc_projection
   get_start/window/window
   windows

.. toctree::
   :maxdepth: 2
   :caption: Physical fields and statistics

   get_start/physical_fields/physical_fields
   get_start/counting/counting
   get_start/corr_2pcf/corr_2pcf
   get_start/corr_2pcf/optimization
   get_start/corr_3pcf/corr_3pcf
   get_start/corr_3pcf_multipole/corr_3pcf_multipole

.. toctree::
   :maxdepth: 1
   :caption: Notebook tutorials

   notebooks/index

.. toctree::
   :maxdepth: 2
   :caption: Reference and validation

   param/param
   benchmark
   release_notes
   citing

Acknowledgements
----------------

We thank `@fastapollo <https://github.com/fastapollo>`_ for a detailed technical
review of PyHermes and for independently proposing several optimization
strategies for the 2PCF and 3PCF estimators in
`Issue #7 <https://github.com/SYSUSPA-Projects/PyHermes/issues/7>`_.
We particularly appreciate the insightful mathematical discussion of spectral
reduction, radial aggregation, and tensor contractions.
