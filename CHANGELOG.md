# Change Log

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

## [0.9.0] - 2026-12-10

- feature: add two option of variation parameters via `mc_parameters_mode`: `central` (change
  `central` of parameter, do not change model observation) and `value` (change current value
  of parameter, update model observation).

## [0.9.0] - 2026-11-17

- feature: add version of model with damping neutrino oscillation.
- fix: fix usage of `detector_selected`, add test for `detector_selected` (v2 only).

## [0.8.1] - 2026-11-02

- chore: explicitly allow ignoring ²³⁸U for while calculating number of fissions for NEQ. This
  became required due to elevated protection level.
- bug: `.root`-data doesn't work currently, will be fixed in a new release of the dag-modelling.

## [0.8.0] - 2026-02-24

- chore: raise minimal Python version to 3.12.
- fix: improve plotting of 2d matrices (detector effects).
- feature: add dynamic versioning.
- feature: add switcher `is_global_normalization_fixed` to control state of `global_normalization` parameter. Default state of it is fixed.

## [0.7.1] - 2026-01-29

- fix: update docstrings, update warnings for `pull_groups`.
- feature: add method of model to sum statistics.

## [0.7.0] - 2025-11-14

- feature: add `mc_parameters` (v2) field to determine wich normalized parameters will be used to produce Monte-Carlo samples. It works with names of parameters from the storage, not their covariance uncertainties aliases.

## [0.6.0] - 2025-11-13

- feature: new versions of model where added: `v1a_neutrino_rate` and `v2`. Calculation is based on total neutrino rate of each reactor.
- fix: `full.covmat.chi2cnp` was removed to avoid confusions. `full.covmat.chi2cnp_alt` was renamed to `full.covmat.chi2cnp`, it is defined as (18)-(19) equations from the [arXiv: 1903.07185](https://arxiv.org/pdf/1903.07185). Only `v1a*` and `v2` were updated.

## [0.5.1] - 2025-11-02

- hotfix: add `absolute_efficiency` group for covariance matrix and pull terms. Works with model `v1a`, and `v1a_distorted`.
- hotfix: update `reactor_refine_data` function for model `v1a_distorted`.

## [0.5.0] - 2025-10-31

- feature: add `v1a_distorted` to study extreme spectral distortions.
- feature: add `covariance_groups` parameter to control passed nuisance parameters to covariance matrix, works only with `strict=False`. Supported for `v1a` and `v1a_distorted`.
- feature: add `pull_groups` parameter to control passed nuisance parameters to `nuisance.pull_extra`. Supported for `v1a` and `v1a_distorted`.
- feature: add `is_absolute_efficiency_fixed` parameter to switch between fixed/variable absolute correlated detector efficiency. Supported for `v1a` and `v1a_distorted`.
- feature: prepare code for reading variable periods of reactor data.
- tests: optimize creation of models, ordering of tests.

## [0.4.2] - 2025-10-17

- chore: disable `numba` caching as it may cause problems for parallel execution. Configurable.
- chore: step `dgm-reactor-neutrino` dependence version to 0.2.2.

## [0.4.1] - 2025-10-16

- feature: validate the version from `data_information.yaml` and use it to determine the
  `source_type` (data format).
- feature: check overridden indices exist (model v1a).
- fix: apply `Abs` transformation to scaled fission fractions. Fit becomes much stable.
- fix: update keys related to graph visualization for [scripts/scripts/run_dayabay.py](extras/scripts/run_dayabay.py).

## [0.4.0] - 2025-10-07

- feature: configure the final binning (v1a) via configuration file of an argument.

## [0.3.0] - 2025-10-06

- feature: model `v1a`, add `detector_included` index to select detectors for the χ² construction.
- update: auto detection of source type skip `parameters` directory natively. Docstring was added.

## [0.2.3] - 2025-10-02

- feature: Add `switch_data` method from version v1a. It can switch model output between real data and Asimov.
- feature: Support all the inputs via `uproot` (`ROOT` is supported just as before).
- feature: v1a, read antineutrino spectra from tsv file (not python).

## [0.2.2] - 2025-09-25

- feature: Add key `leading_mass_splitting_3l_name` to switch between |Δm²₃₂| and |Δm²₃₁| to v1a version. In Day Bay official analysis |Δm²₃₂| as leading mass splitting.
- feature: Add key `override_cfg_files` that allows to override paths to configuration files. Key is supported for models v1+.
- feature: Remove `source_type` parameter from version v1+. Now `source_type` is determined automatically from `path_data`. To override default value, just path `path_data` to your model.

## [0.2.1] - 2025-09-08

- chore: Unify and version models and scripts, sync models with public (non-dev).
- fix: Unify the code, which disables implicit numpy multithreading.
- chore: Proper verbosity configuration via `set_verbosity`.
- chore: update `dag-modelling` dependency version.

## [0.2] - 2025-07-29

- First PYPI version.

## [0.1] - 2025-07-29

The first (pre)release version.
