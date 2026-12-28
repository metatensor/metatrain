.. _changelog:

Changelog
=========

All notable changes to ``metatrain`` are documented here, following the `keep a
changelog <https://keepachangelog.com/en/1.1.0/>`_ format. This project follows
`Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

.. Possible sections for each release:

.. Fixed
.. #####

.. Added
.. #####

.. Changed
.. #######

.. Removed
.. #######

Unreleased
-----------------------------

Fixed
#####

- Per-atom targets with "::" in the name are written with "__" in XYZ files to
  avoid reading problems (#1382).

Added
#####

- DPA3 can now load frozen DeePMD-kit models (``.pth``) via ``dpa3_model``.

Changed
#######

Removed
#######

Version 2026.5 - 2026-12-22
-----------------------------

Fixed
#####

- Uncertainties and ensembles of LLPR checkpoints from before version 7 are no longer
  multiplied a second time by the scales of the wrapped model (#1376).
- Targets whose values are all zero for an atomic type, such as spin densities of
  elements found only in closed-shell molecules, no longer become NaN when their
  scales are removed during training (#1368).
- Fine-tuning checkpoints saved before ``non_conservative_forces`` was renamed to
  ``non_conservative_force`` works again: the old name is renamed when the
  checkpoint is loaded, and training options that still use it give a deprecation
  warning (#1291).
- PET with smooth attention weights are now computed in log space with soft-capping,
  and it no longer yields NaN forces, stresses and parameter gradients in float32 when
  the neighbor that the central atom attends to most sits deep in the cutoff tail (#1356).
- Restarting FlashMD, FlashMD-symplectic, MACE, DPA3, SPACE and LLPR trainings now
  stops at ``num_epochs`` instead of running ``num_epochs`` more epochs, as in PET.
- Datasets from XYZ files containing at least one missing stress/virial
  would silently disable stress/virial training. Now partially missing data
  is  accepted and the trainings run on the available data (#1344).
- PET's bump cutoff is evaluated as a sigmoid, removing a float32 energy staircase
  near the cutoff (#1340).
- Memmap datasets support variant targets such as ``energy/gs`` (#1334).
- Corrected type annotations to match existing runtime behavior (#1325).
  Lint and formatting environments now install the project dependencies.
- PET computes forces and stresses for batches of several structures faster
- The ``"solver"`` adaptive cutoff of PET now finds the per-atom cutoff by bisection
  instead of a Newton-bisection hybrid, which could get trapped in a two-cycle and
  return an unconverged cutoff (wrong by up to ~1.5 Å) for some atoms. This made
  energies jump by tens of meV under tiny displacements. Exported models must be
  re-exported to pick up the fix (#1324).
- Datasets read using ASE (e.g. ``.xyz`` files) with property names treated specially by
  ASE (e.g. ``charges``, ``magmoms``) can be read (#1320).
- PET models with ``featurizer_type: feedforward`` (the default) now export an
  ``interaction_range`` of ``(num_gnn_layers + 1) * cutoff`` instead of
  ``num_gnn_layers * cutoff``. The feedforward featurizer performs one more
  message passing step after the last GNN layer, so the previous value was too
  small by one cutoff, which could lead to truncated atomic environments in
  simulation engines relying on ``interaction_range`` (e.g. for domain
  decomposition) (#1296).
- Ensemble losses (``gaussian_nll_ensemble``, ``gaussian_crps_ensemble`` and
  ``empirical_crps_ensemble``) now work for targets with components, such as
  ``non_conservative_force``, instead of failing when the mean and variance
  blocks are built.
- PET now symmetrizes and divides by the cell volume the predictions of
  ``non_conservative_stress/<variant>`` targets, as it already did for
  ``non_conservative_stress``.
- ``MemmapDataset`` can now load generic targets with a variant (e.g.
  ``non_conservative_stress/<variant>``), instead of failing with
  ``'<name>/<variant>' is not a valid label name``.
- Dataset merging and training restarts now accept equivalent unit spellings
  such as ``A`` and ``angstrom`` or ``eV/A^3`` and
  ``eV/angstrom^3``, avoiding false unit incompatibility errors.
- PET attention now excludes keys with a zero cutoff factor with ``-inf`` instead of
  penalising them with ``log(1e-15)``.
- SPACE now creates the property labels of the ``feature`` output on the device of the
  systems.
- Continuing training from a SPACE checkpoint fine-tuned with ``inherit_heads`` no
  longer copies the inherited weights again.
- SPACE's per-block validation errors (``log_separate_blocks``) are now correct for
  atomic-basis targets.
- LLPR uncertainties of SPACE models trained on several targets are now correct.
- FlashMD models can now be evaluated for any subset of their outputs.
- PET with ``transformer_type: PreLN`` now adds the residual connection of the
  attention output to the node embeddings when ``d_node`` equals ``d_pet``. It was
  previously dropped, so the incoming node embeddings were discarded in each
  transformer layer (#1314).
- Exporting a SPACE model no longer deletes its gradient models, so the model can
  still be used after it is exported (#1317).
- LLPR uncertainties and ensembles of per-atom targets now include the scales of each
  atomic type, instead of using the same scale for all of them (#1286).
- Training with rotational augmentation no longer fails on targets split by atomic
  type when some batches have no atomic type in common (#1286).
- LLPR accumulates the covariance in float64, so that the uncertainties of float32
  models no longer depend on the order of the batches (#1286).

Added
#####

- PET can now randomly vary the number of neighbors of the adaptive cutoff during training. (#1356)
- Extenders as a new concept in metatrain. They can be used to augment the capabilities
  of architectures (#1209).
- PET has a smoother attention cutoff for central tokens, that makes the attention weights
  proportional to the cutoff weights. (#1330)
- The experimental DPA3 architecture can now be used with LLPR (#1335).
- SPACE models can now be fine-tuned on targets they were not trained on, optionally
  initializing the new heads from existing ones with ``inherit_heads``.
- Added ``experimental.lorem`` architecture (*Learning Long-Range
  Representations with Equivariant Messages*, https://arxiv.org/abs/2507.19382).
- ``mtt eval`` can measure the O(3) equivariance error of a model (``equivariance``
  section of the eval options), optionally saving the O(3)-averaged predictions and
  their variance.
- ``mtt eval`` options gained a ``log_separate_blocks`` flag, matching the training
  hyperparameter of the same name, to report all metrics separately for each block of
  each target instead of aggregated over the whole target.
- LLPR uncertainties and ensembles for targets with several blocks, such as spherical
  targets and targets in an atomic basis, and for SPACE and MACE (#1286).
- Ensemble losses for targets with several blocks (#1286).
- PET heads/readouts can be configured with the ``d_head`` (now optionally separate
  for node and edge heads), ``head_type``, ``num_head_layers`` and
  ``readout_type`` hyperparameters, globally or per target (#1308).
- LLPR supports PET with ``head_type: per_block`` and ``readout_type: one-hot``
  (#1308).
- LLPR models can drop their covariances and keep only the ensembles, with
  ``LLPRUncertaintyModel.remove_covariances()`` (#1308).
- ``tox -e lint`` checks that all dependencies, including extras, have licenses
  compatible with BSD-3-Clause (#1362).
- A ``field_mse`` loss for scalar fields expanded on an atom-centred Gaussian basis,
  weighting the error of the coefficients with the overlap or Coulomb matrix of the
  basis (#1368).
- PET's learning rate can stay at its base value for a ``hold_fraction`` of the steps
  after the warmup (#1368).

Changed
#######

- LLPR calibrates one factor for each property of each block of the targets
  (#1286).
- The last-layer features of MACE and SPACE have the keys and components of their
  target (#1317).
- ``ModelInterface.supported_outputs()`` returns a ``TargetInfo`` for each output,
  with its layout, instead of a ``ModelOutput`` (#1317).
- ``mtt::aux::mace_features`` has one block for each irrep, with repeated irreps
  along the ``i_irrep`` property (#1317).
- SOAP-BPNN uses the non-legacy implementation (``legacy: false``) by default.
- We now require Python >= 3.11.

Removed
#######

- SOAP-BPNN no longer exposes last-layer features for its spherical and Cartesian
  targets, so LLPR is not available for them (#1317).
- ``python-hostlist`` (GPL-licensed) is no longer a dependency. SLURM node lists are
  now parsed by metatrain itself (#1362).
- SOAP-BPNN only predicts scalar targets. Spherical and Cartesian targets are now
  predicted by adding the ``tensor_basis`` extender to the training options, and the
  ``add_lambda_basis`` hyperparameter moved to the extender. SOAP-BPNN checkpoints
  with tensorial targets can no longer be loaded.

Version 2026.4.1 - 2026-09-25
-----------------------------

Fixed
#####

- ``ZBL`` now accepts every spelling of the angstrom that metatomic accepts
  (``angstrom``, ``Angstrom``, ``A``, ...), instead of only the exact string
  ``angstrom``.

Added
#####

- The DPA3 architecture now can load pretrained multi-task DPA3 models.

Changed
#######

- Models now check that the model hypers passed for restarting are the same as
  those used for the original training. If no model hypers are specified in the
  yaml file for restarting, that is fine, only the ones explicitly specified
  will be checked.

Removed
#######

Version 2026.4 - 2026-08-11
-----------------------------

Fixed
#####

- The distributed composition fit no longer sees duplicated samples on shards of uneven
  size, which slightly biased the fitted weights whenever the dataset size was not
  divisible by the number of ranks.
- The ``Scaler`` now attaches the neighbor lists required by the additive models
  itself, instead of relying on a previous fit having attached them to the systems as
  a side effect.
- ``DiskDatasetWriter`` in append mode now continues the entry numbering of the
  existing zip instead of restarting from zero.
- Loading a checkpoint newer than the installed architecture now raises a clear error
  asking to upgrade metatrain, instead of a confusing upgrade failure.

Added
#####

- ``mtt train`` now fails early when launched with more than one SLURM task
  while distributed training is disabled or not supported by the architecture,
  instead of silently running one full copy of the training per task.
- ``max_atoms_per_batch`` now works with ``DiskDataset``: ``DiskDatasetWriter``
  stores the number of atoms of every structure in a ``metadata/atom_counts.npy``
  file, which the sampler reads without opening every entry in the zip.
- Possibility to avoid warm-up in ``mtt eval`` with the ``--no-warm-up`` flag.
- Possibility to skip the final RMSE/MAE evaluation in ``mtt train`` with the
  ``final_eval`` input.
- Possibility to avoid printing stats in ``mtt train`` with the ``print_stats`` input.
- Optional per-system charge and spin-multiplicity conditioning for PET. Enabled via the
  ``system_conditioning`` model hyperparameter, with per-system ``charge`` and
  ``spin_multiplicity`` provided as ``extra_data``.
- ``mtt eval`` can now write predictions in the memory-mapped ``MemmapDataset`` layout
  by passing an output path ending in a path separator (e.g. ``-o predictions/``). The written
  directory can be read back directly as a ``systems: read_from:`` dataset, which is
  useful for very large evaluation runs.
- MACE architecture now supports multi-headed MACE models through the ``mace_head_name`` hyperparameter.
- Moved composition model and scaler to standalone architectures.
  They can be trained, exported, and run for inference on their own
  (``architecture: {name: composition | scaler}``), in addition to being
  used inside the other architectures.
- The ``atomic_baseline`` and ``fixed_scaling_weights`` hyperparameters now also accept
  paths to pretrained composition/scaler checkpoints, which are loaded and reused instead
  of being refitted from the training data.
- Rotational augmentation now supports atomic-basis targets and Cartesian targets of
  rank > 2.
- Atom-pair (``sample_kind: atom_pair``) targets are now supported for ``scalar``,
  ``cartesian``, and ``spherical`` target types.
- LLPR energy ensembles can now return explicit ``positions`` and ``strain`` gradients,
  giving per-member forces and virials, and hence their uncertainty, straight from the
  exported model.

Changed
#######

- The ``experimental.phace`` architecture was renamed to ``experimental.space``
  ("Smooth Physical Architecture with Compact Equivariants"). The old name is gone:
  the ``phace`` optional dependency is now ``space``, and existing checkpoints, which
  record the old architecture name, will no longer load.
- The ``distributed`` training option is now optional and deprecated: when it
  is not set, distributed training is enabled exactly when the job runs under
  more than one SLURM task.
- ``DiskDataset`` reading now scales to zips with millions of files: the archive is
  indexed once at construction and dataloader workers read from the index, instead of
  each re-parsing the whole zip (which could take minutes and tens of GB of RAM). The
  format is also validated at construction, with clear error messages for invalid zips.
- The ``DiskDataset`` now uses the ``key`` option of targets (i.e. it looks for that key
  in the dataset, instead of looking for the target name).
- Avoid reindexing of spherical atomic basis targets during densification and
  padding of atomic types.
- PET requests a non-strict neighbor list and filters out-of-cutoff pairs internally.
- The composition model moved from ``metatrain.utils.additive.CompositionModel`` to
  ``metatrain.composition.CompositionModel``.
- O(3) data augmentation is delegated to the ``metatomic.torch.o3`` module, requiring
  ``metatomic-torch >= 0.1.17``. Random transformations are now drawn from the torch
  RNG instead of scipy/numpy, which changes fixed-seed training trajectories.
- ``RotationalAugmenter`` is now ``O3Augmenter``, with a ``group`` option selecting
  the transformations to sample (``"O3"`` or ``"inversions"``). The PhACE
  ``InversionAugmenter`` was removed in its favor.
- The scaler model moved from ``metatrain.utils.scaler.Scaler`` to
  ``metatrain.scaler.Scaler``.
- ``Scaler``'s forward method no longer applies scales. Instead it returns the scales for
  each target. To apply scales use ``Scaler.apply_scales``. This is because the previous
  behavior was not compatible with the forward method of ``ModelInterface``.

Removed
#######

- The ``spherical`` package is no longer a test dependency, and the
  ``utils.testing.equivariance`` helpers are gone: the equivariance test suite now
  rotates systems and reference outputs with ``metatomic.torch.o3`` directly.

Version 2026.3.1 - 2026-07-01
-----------------------------

Fixed
#####

- Fixed a bug for FlashMD symplectic and new metatomic singular standard outputs.
- Fixes in PET and LLPR to make upet work.

Version 2026.3 - 2026-06-26
-----------------------------

Added
#####

- Allow extraction of the outputs of arbitrary internal layers in PET. These are
  requested model outputs named with a ``"mtt::feature::<layer_name>"`` when running
  inference of a PET checkpoint programmatically.
- Metatrain now supports spherical targets where the irreps are different for each
  atomic species. All models that support spherical targets have been adapted to
  support this situation.
- Metatrain now supports spherical rank 2 targets (although only PET can handle
  them for now).
- Generated JSON schema to validate yaml files passed to ``mtt train``. It is
  included in the online documentation and can be used e.g. with VScode for
  autocomplete, documentation and validation.

Fixed
#####

- Fixed memory leak in ``mtt eval`` where ``ASEWriter`` and ``MetatensorWriter``
  accumulated all systems and predictions in memory, causing OOM for large datasets.
  Both writers now stream output to disk per batch.
- Fixed scaling of ``non_conservative_stress`` during training using
  ``per_structure_targets`` when fitting scaler weights and correctly ignoring NaN
  stress entries. This will produce different training runs when
  ``non_conservative_stress`` is a target.
- Validation errors issued by pydantic have been made clearer.

Changed
#######

- ``ASEWriter`` now writes each batch to disk immediately. If a run is interrupted,
  the output file will contain all batches that completed before the interruption
  (previously no output was produced until the run finished).
- ``MaskedDOSLoss`` has been renamed and refactored to a more general
  ``ShiftAgnosticMSE``.
- Code has been adapted to work with ``metatensor-core>=0.2.0`` and ``metatomic>0.1.12``
  which had breaking changes.

Version 2026.2.1 - 2026-03-03
-----------------------------

Fixed
#####

- Fixed a bug affecting model retrieval and loading on Windows.

Version 2026.2 - 2026-02-28
---------------------------

Fixed
#####

- Reduced memory usage for training runs without gradient targets.
- A restarted training run will now run only for the residual number of epochs, instead
  of the full number of epochs specified in the ``options.yaml`` file.
- Fixed overflow of atomic indices in ``MemmapDataset`` for very large datasets.
- Fixed a problem with the displayed metrics when training with mixed-stress datasets.
- Fixed edge cases affecting isolated-atom structures in PET and FlashMD.
- Architectures relying on metatrain's ``Scaler`` can now be called requesting no
  outputs. This was broken previously.

Added
#####

- New ``Classifier`` architecture for classification tasks.
- Added support for distributed LLPR calibration.
- Added CRPS calibration for LLPR uncertainties and CRPS loss for LLPR ensembles.
- Zero-sized validation sets are now allowed.

Changed
#######

- LLPR models will not run final evaluation after training.
- LLPR models now rely on a Cholesky decomposition for improved numerical stability.
- Omitting the cell is now allowed for ``MemmapDataset`` in cases where all systems in
  the dataset are fully non-periodic.

Removed
#######

- Removed the ``deprecated.nanopet`` architecture.

Version 2026.1 - 2026-01-07
---------------------------

Fixed
#####

- Uncertainty quantification is now possible on non-conservative forces.
- Fixed a small bug in the implementation of the density of states (DOS) loss function.

Added
#####

- Metatrain now features the ``experimental.mace`` architecture.
- Most architectures now support bounds on the number of atoms in a single batch via the
  ``batch_bounds`` hyperparameter.
- The PET architecture now supports an adaptive cutoff functionality to make the
  number of neighbors more uniform across different atoms and environments.
- The PET architecture now features a temperature hyperparameter for the softmax
  operation in attention.
- The FlashMD architecture added fine-tuning capabilities similar to those of PET.
- Metatrain now has a simpler CLI interface for HuggingFace models

Changed
#######

- SOAP-BPNN and MCoV now use species embeddings by default, allowing for better
  scalability and speed. The traditional SOAP-BPNN (and associated MCoV) architecture
  can be accessed by setting ``legacy: True``
- Metatrain won't error if the validation set is smaller than the batch size.
- Composition model settings have been consolidated under the ``atomic_baseline``
  hyperparameter.

Version 2025.12 - 2025-11-25
----------------------------

Fixed
#####

- Improved computational efficiency of the SOAP-BPNN architecture.
- Improved computational efficiency of ``DiskDataset``.
- Longe-range featurizer now also works with 2D periodic boundary conditions.

Added
#####

- An option to inherit head weights during fine-tuning
- DOS loss for training on the electronic density of states
- A method to train on mixed-stress datasets by setting stresses in non-periodic
  structures to NaN.
- Support to train target variants defined by <base>/<variant> (i.e. ``energy/PBE``).
  Variants can be selected as a property to be predicted by an engine as opposed to a
  base target (i.e. ``energy``).
- The ``LLPR`` architecture now allows training LLPR ensembles by backpropagation after
  their creation from the LLPR covariance. This includes support for multi-GPU training.

Changed
#######

- Raise an error (instead of warning) if energies gradients are direct targets and do
  not have a "non_conservative" prefix

Version 2025.11 - 2025-10-20
----------------------------

Fixed
#####

- Training speed has been improved for all neural network models.
- Multi-GPU training with multiple datasets, each with different targets, now works
  correctly.
- It is now possible to train on multiple force/stress targets without errors.

Added
#####

- A new dataset format, ``MemmapDataset``, allows storing data on disk in a
  memory-mapped format, improving performance compared to ``DiskDataset`` on some
  filesystems.
- FlashMD was added as a new architecture allowing long-stride molecular dynamics
  simulations. Its implementation is based on PET.

Changed
#######

- ``PET`` model received a major update, including new default hyperparameters, a new
  transformer architecture, and a new featurizer. Please refer to the updated
  documentation for more details.
- The SOAP-BPNN and PET trainers now uses a cosine annealing learning rate scheduler
  with warm-up.
- ``NanoPET`` has been deprecated in favor of the stable ``PET`` architecture. The
  ``deprecated.nanopet`` architecture is still available for loading old checkpoints.
- The ``NanoPET`` and ``GAP`` architectures now use the new composition model, and the
  old composition model has been removed.
- The ``LLPR`` module is now a stable architecture, instead of a utility module. It can
  be trained from the command line in the same way as other architectures.
- We now require Python >= 3.10.
- The ``Scaler`` model in metatrain now calculates per-block and per-property scales.
  For atomic targets, it calculates per-element scales.

Removed
#######

- The ``deprecated.pet`` architecture has been removed.

Version 2025.10 - 2025-09-09
----------------------------

Fixed
#####

- Fixed a bug with the composition model during transfer-learning

Changed
#######

- Refactored the ``loss.py`` module to provide an easier to extend interface for custom
  loss functions.
- Updated the trainer checkpoints to account for changes in the loss-related hypers.

Version 2025.9.1 - 2025-08-21
-----------------------------

Fixed
#####

- Fixed incompatibilities with PET-MAD when updating checkpoints and exporting


Version 2025.9 - 2025-08-18
---------------------------

Added
#####

- Use the best model instead of the latest model for evaluation at the end of training.
- Log the best epoch when loading checkpoints.
- Allow changing the scheduler factor in PET.
- Introduce checkpoint versioning and updating.
- Added CI tests on GPU.
- Log the number of model parameters before training starts.
- Add additional logs to the checkpoints, model, and output directories at the end of
  training.
- Cache files locally and re-use them when downloading checkpoints and models from
  Hugging Face.
- ``extra_data`` is now a valid section in the ``options.yaml`` file, allowing users to
  add custom data to the training set. The data is included in the dataloader and can be
  used in custom loss functions or models.
- ``mtt eval`` can now evaluate models on a ``DiskDataset``.

Changed
#######

- Updated to a new general composition model.
- Updated to a new implementation of LLPR.

Fixed
#####

- Fixed ``device`` and ``dtype`` not being set during LoRA fine-tuning in PET.
- Log messages are now shown when training with ``restart="auto"``.
- Fixed incorrect sub-section naming in the Wandb logger.

Version 2025.8 - 2025-06-11
---------------------------

Changed
#######

- Checkpoints for fine-tuning files are now passed from the ``options.yaml``.

Version 2025.7 - 2025-05-27
---------------------------

Changed
#######

- Metatrain is now built on top of ``metatomic`` instead of
  ``metatensor.torch.atomistic``. Please refer to https://docs.metatensor.org/metatomic/
  to find how to use the new models.

Version 2025.6 - 2025-04-28
---------------------------

Fixed
#####

- ``PET`` can now evaluate on single-atom structures without crashing
- The metatrain dataloader doesn't load all batches ahead of each epoch anymore

Added
#####

- ``NanoPET`` and ``PET`` can now train on non-conservative stresses
- Users can now choose the name of the extension directory in ``mtt train`` and
  ``mtt export`` via the ``--extensions`` (or ``-e``) option
- Update to ``metatensor-torch-0.7.6``, adding support for torch 2.7
- ``PET`` now supports gradient clipping as a new training hyperparameter

Changed
#######

- Training and exporting models without extensions will no longer lead to the creation
  of an empty directory for the extensions
- The SOAP-BPNN model now uses ``torch-spex`` instead of ``featomic`` as its SOAP
  backend
- ``PET`` from the previous version is now deprecated and accessible as
  ``deprecated.pet``, while the old ``NativePET`` (``experimental.nativepet``) is
  now called ``PET`` (``pet`` from training option files)
- The Angstrom character is now represented as ``A`` and not ``Å`` in the training logs

Version 2025.5 - 2025-04-13
---------------------------

Fixed
#####

- Fix more composition model issues

Added
#####

- Update to ``metatensor-torch-0.7.5`` to allow training on ``non_conservative_forces``
  and  ``non_conservative_stress`` targets
- Add ``NativePET`` as a readable, efficient, backward-compatible PET implementation
- Added Wandb logger
- Save loss history in a ``.csv`` file

Version 2025.4 - 2025-03-29
---------------------------

Changed
#######

- upgraded to ``metatensor.torch`` 0.7.4, which gives access to batched ASE evaluation

Version 2025.3 - 2025-03-25
---------------------------

Fixed
#####

- Fixed a bug in the composition model, affecting SOAP-BPNN and nanoPET

Changed
#######

- :func:`metatrain.util.io.load_model` does not copy a remote model to the current
  directory.

Version 2025.2 - 2025-03-11
---------------------------

Added
#####

- Implement a long-range featurizer as a utility for all models
- Speed up system preparation

Changed
#######

- Remove biases in SOAP-BPNN's linear layers

Fixed
#####

- Fix NanoPET multi-GPU error message
- Fix ``device`` for fixed composition weights

Version 2025.1 - 2025-02-20
---------------------------

Added
#####

- Support for Python 3.13 and ``ase`` >= 3.23

Fixed
#####

- Some irrelevant autograd warnings

Version 2025.0 - 2025-02-19
---------------------------

Added
#####

* First release outside of the lab
