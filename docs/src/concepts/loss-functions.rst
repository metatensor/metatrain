.. _loss-functions:

Loss functions
==============

``metatrain`` supports a variety of loss functions, which can be configured in the ``loss`` subsection of the ``training`` section for each ``architecture`` in the options file.
The loss functions are designed to be flexible and can be tailored to the specific needs of the dataset and of the predicted targets.


Loss function configurations in the ``options.yaml`` file
---------------------------------------------------------

A common use case is the training of machine-learning interatomic potentials (MLIPs), where the training targets include energies, forces, and stress/virial.

The loss terms for energy, forces, and stress can be specified as:

.. code-block:: yaml

  loss:
    energy:
      type: mse
      weight: 1.0
      reduction: mean
      forces:
        type: mse
        weight: 1.0
        reduction: mean
      stress:
        type: mse
        weight: 1.0
        reduction: mean

Here, ``forces`` and ``stress`` refer to the gradients of the ``energy`` target with respect to atomic positions and strain, respectively, assuming these gradients have been requested in the training set configuration.

Another common scenario is when only the loss function type needs to be specified, while default values are acceptable for the other parameters. In that case, the configuration can be further simplified to:

.. code-block:: yaml

  loss:
    energy:
      type: mse
      forces: mae
      stress: huber

where, for example, different types of losses are requested for different targets.
This is equivalent to the more detailed configuration:

.. code-block:: yaml

  loss:
    energy:
      type: mse
      weight: 1.0
      reduction: mean
      forces:
        type: mae
        weight: 1.0
        reduction: mean
      stress:
        type: huber
        weight: 1.0
        reduction: mean
        delta: 1.0

When all targets and their gradients should use the same loss function with equal weights and reductions, it is also possible to use the global shorthand

.. code-block:: yaml

  loss: mse

which sets the loss type to mean squared error (MSE) for all targets and, if present, for all their gradients.

This example assumes that the training set contains a target named ``energy``, and that gradients with respect to both atomic positions (forces) and strain (stress/virial) have been requested.
If the energy target has a custom name (e.g., ``mtt::etot``), the loss configuration should use that name instead:

.. code-block:: yaml

  loss:
    mtt::etot:
      type: mse
      weight: 1.0
      reduction: mean
      forces:
        type: mse
        weight: 1.0
        reduction: mean
      stress:
        type: mse
        weight: 1.0
        reduction: mean
  ...
  training_set:
    systems:
    ...
    targets:
      mtt::etot:
        quantity: energy
        forces: true  # or some other allowed configuration
        stress: true  # or some other allowed configuration
    ...

Mind that, in the case the target name is not ``energy``, the key ``quantity: energy`` in the target definition must be present to specify that this target corresponds to energies.
This allows ``metatrain`` to associate the correct gradients (forces and stress/virial) when requested.
Both the explicit MLIP configuration (with separate ``energy``, ``forces``, and ``stress`` entries) and the global shorthand ``loss: mse`` are thus mapped to the same internal representation, where loss terms are specified explicitly per target and per gradient.


Internal configuration format
-----------------------------

The internal configuration used by ``metatrain`` during training is a more detailed version of the examples shown above, where each target has its own loss configuration and an optional ``gradients`` subsection.

The example above where the loss function is MSE for energy, forces, and stress is thus represented internally as:

.. code-block:: yaml

  loss:
    energy:
      type: mse
      weight: 1.0
      reduction: mean
      gradients:
        positions:
          type: mse
          weight: 1.0
          reduction: mean
        strain:
          type: mse
          weight: 1.0
          reduction: mean

This internal format is also available to users in the options file. It can be used to handle general targets and their "non-standard" gradients, those that are not simply forces or stress (for example, custom derivatives with respect to user-defined quantities).

Generally, each loss-function term accepts the following parameters:

:param type: This controls the type of loss to be used. The default value is ``mse``, and other standard options are ``mae`` and ``huber``, which implement the equivalent PyTorch loss functions `MSELoss <https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html>`_, `L1Loss <https://docs.pytorch.org/docs/stable/generated/torch.nn.L1Loss.html>`_, and `HuberLoss <https://docs.pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html>`_, respectively.
   There are also "masked" versions of these losses, which are useful when using padded targets with values that should be masked before computing the loss. The masked losses are named ``masked_mse``, ``masked_mae``, and ``masked_huber``.
   All loss types implemented in ``metatrain`` are registered in the :class:`~metatrain.utils.loss.LossType` enumeration, which can be used as a reference for available options.
:param ``weight``: This controls the weighting of different contributions to the loss (e.g., energy, forces, virial, etc.). The default value of 1.0 for all targets works well for most datasets, but can be adjusted if required.
:param ``reduction``: This controls how the overall loss is computed across batches. The default for this is to use the ``mean`` of the batch losses. The ``sum`` function is also supported.

Some losses, like ``huber``, require additional parameters to be specified:

:param delta: This parameter is specific to the Huber loss functions (``huber`` and ``masked_huber``) and defines the threshold at which the loss function transitions from quadratic to linear behavior. The default value is 1.0.


Masked loss functions
---------------------

Masked loss functions are particularly useful when dealing with datasets that contain padded targets. In such cases, the loss function can be configured to ignore the padded values during the loss computation.
This is done by using the ``masked_`` prefix in the loss type. For example, if the target contains padded values, you can use ``masked_mse`` or ``masked_mae`` to ensure that the loss is computed only on the valid (non-padded) values.
The values of the masks must be passed as ``extra_data`` in the training set, and the loss function will automatically apply the mask to the target values. An example configuration for a masked loss is as follows:

 .. code-block:: yaml

  loss:
    energy:
      type: masked_mse
      weight: 1.0
      reduction: sum
      forces:
        type: masked_mae
        weight: 0.1
        reduction: sum
  ...

  training_set:
    systems:
    ...
    targets:
      mtt::my_target:
        ...
    ...
    extra_data:
      mtt::my_target_mask:
        read_from: my_target_mask.mts


.. _shift-agnostic-loss:

Shift Agnostic MSE Loss Function
---------------------------------

The shift agnostic MSE loss function is a specialized loss function designed for training on targets where the reference is not fixed.
It finds the rigid shift between targets and predictions that minimizes the MSE. Then it returns the MSE for that shift. NaNs in the
target are simply ignored.

An example of such a target is the electronic density of states (DOS), where the energy reference is not well defined.

For the optimal rigid shift, two additional components might be added to the loss function:

- A penalty on the gradient for regions where the target is NaN, to make the predictions for that region smoother.

.. code-block:: python

    gradient_penalty_loss = torch.trapezoid(aligned_predictions_gradient[NaN_mask]**2, x_axis = tmap_properties_grid)

- A contribution from the cumulative profiles.

.. code-block:: python

    cumulative_aligned_predictions = torch.cumulative_trapezoid(aligned_predictions, x = tmap_properties_grid)
    cumulative_targets = torch.cumulative_trapezoid(targets, x = tmap_properties_grid)
    cumulative_loss = torch.trapezoid((cumulative_aligned_predictions - cumulative_targets)**2, x_axis = tmap_properties_grid[1:])

Each component can be weighted independently to tailor the loss function to specific training needs.

.. code-block:: python

    loss = (mse +
            grad_penalty_weight  * gradient_penalty_loss +
            int_weight * cumulative_loss)

To use this loss function, you can refer to this code snippet for the ``loss`` section in your YAML configuration file:

.. code-block:: yaml

    loss:
      mtt::target_name:
        type: "shift_agnostic_mse"
        grad_penalty_weight : 1e-4
        int_weight: 2.0
        reduction: "mean"

The values used in the above example are the ones used for PETMADDOS training and can be a reasonable starting point for other applications.

See :class:`~metatrain.utils.loss.ShiftAgnosticMSE` for more details on the implementation and parameters of this loss function.

Ensemble Loss Function
----------------------

An :ref:`arch-llpr` ensemble can be further trained to improve its uncertainty quantification.
This is done by using the :py:class:`metatrain.utils.loss.TensorMapEnsembleLoss` function, which implements strictly proper scoring rules for probabilistic regression.

Two of the available losses assume a Gaussian predictive distribution and operate only on the ensemble-predicted mean :math:`\mu` and standard deviation :math:`\sigma`.
The third option, the empirical CRPS, uses the full ensemble of predictions and does not rely on any parametric assumption.

- The Gaussian Negative Log-Likelihood (NLL) loss maximizes the likelihood of the observed data under a Gaussian predictive model.
  It encourages sharp predictions and is statistically optimal when the residual noise is well described by a Gaussian distribution.
  Internally, this option uses :py:class:`torch.nn.GaussianNLLLoss`.

  YAML configuration:

  .. code-block:: yaml

      loss:
        mtt::target_name:
          type: gaussian_nll_ensemble


- The analytical Gaussian Continuous Ranked Probability Score (CRPS) evaluates the integrated squared difference between the predicted and (assumed) Gaussian cumulative distribution functions.
  It is given by

  .. math::

        \mathrm{CRPS}(\mu, \sigma; y) =
        \sigma \left[
          \frac{1}{\sqrt{\pi}}
          - 2\phi\left(\frac{y - \mu}{\sigma}\right)
          - \frac{y - \mu}{\sigma}
            \left(2\Phi\left(\frac{y - \mu}{\sigma}\right) - 1\right)
        \right],

  where :math:`\phi` and :math:`\Phi` denote the standard normal density and cumulative distribution functions.

  YAML configuration:

  .. code-block:: yaml

      loss:
        mtt::target_name:
          type: gaussian_crps_ensemble


- The empirical Continuous Ranked Probability Score does **not** assume a Gaussian predictive distribution.
  Instead, it evaluates the CRPS directly from the ensemble predictions :math:`\{x_j\}_{j=1}^M`.
  For a target value :math:`y`, the empirical CRPS is

  .. math::

        \mathrm{CRPS}_{\mathrm{emp}}(\{x_j\}, y)
        = \frac{1}{M} \sum_{j=1}^M |x_j - y|
          - \frac{1}{2 M^2} \sum_{j=1}^M \sum_{k=1}^M |x_j - x_k|.

  This scoring rule is strictly proper for arbitrary predictive distributions and therefore leverages the full ensemble to learn non-Gaussian forms of uncertainty.

  YAML configuration:

  .. code-block:: yaml

      loss:
        mtt::target_name:
          type: empirical_crps_ensemble


In practice, all three scoring rules encourage calibrated uncertainty estimates, but with different characteristics.
The Gaussian NLL is quadratic in the residual and therefore more sensitive to large deviations.
The analytical Gaussian CRPS grows linearly with the residual and often yields smoother behaviour when the residual distribution departs from strict Gaussianity.
The empirical CRPS is fully non-parametric and can in principle capture skewness, multimodality, or other non-Gaussian features present in the ensemble predictions.


.. _field-mse:

Loss on fields in an atom-centred basis
---------------------------------------

The ``field_mse`` loss is for targets that are the coefficients :math:`c_i` of a scalar field, such as the electron density, expanded on atom-centred Gaussian functions, :math:`\rho(r) = \sum_i c_i \phi_i(r)`.
These functions are neither orthogonal nor normalised, so the same error on two coefficients can mean very different errors on the field.
The loss of a system is the squared error of the field in the norm given by ``metric``, averaged over the systems with the ``mean`` reduction:

.. math::

    \mathcal{L} = \Delta c^T M \, \Delta c ,

where :math:`\Delta c` is the difference between predicted and reference coefficients and :math:`M` is a two-centre matrix of the basis:

- with ``metric: overlap``, :math:`M_{ij} = \int \phi_i \phi_j \, dr` and the loss is :math:`\int |\rho_\mathrm{pred} - \rho_\mathrm{ref}|^2 \, dr`;
- with ``metric: coulomb``, :math:`M_{ij} = \iint \phi_i(r) \phi_j(r') / |r - r'| \, dr \, dr'` and the loss is the electrostatic self-energy of the error of the field.

.. code-block:: yaml

    loss:
      mtt::density:
        type: field_mse
        metric: coulomb
        aux_basis: def2-universal-jfit.json

The target must be a spherical target in an atomic basis (``irreps`` given for each atomic type) with one sample for each atom, for non-periodic systems. The loss takes the following parameters:

:param metric: ``overlap`` (the default) or ``coulomb``.
:param aux_basis: the basis set the coefficients refer to. It is either a file in the `JSON format of the Basis Set Exchange <https://molssi-bse.github.io/basis_set_exchange/>`_, or the name of a basis set there, which requires the ``basis_set_exchange`` package.
:param mask_zero_targets: for spin densities, give a zero loss to the systems whose reference coefficients are all exactly zero. Default: ``false``.
:param sign_invariant_singlets: for spin densities, compare the systems whose reference integrates to less than 0.5 in absolute value with both signs of the reference, and keep the smaller error. Default: ``false``.

The two spin options compare the predictions with the reference as stored in the dataset, so the ``atomic_baseline`` of the target must be fixed to zero.

The coefficients must follow the conventions of PySCF for the order and the normalisation of the functions, described in :py:mod:`metatrain.utils.atomic_basis.basis`.
Shells of the same angular momentum are taken in the order of the basis set file. This order can differ between the Basis Set Exchange and the file distributed with a quantum chemistry code, in which case the file of the code that computed the coefficients should be converted and used (``bse convert-basis``).
