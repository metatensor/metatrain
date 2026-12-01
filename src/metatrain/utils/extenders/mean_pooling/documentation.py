r"""
Mean pooling
============

Mean pooling is a readout for intensive scalar targets. Repeating a periodic
cell describes the same crystal, so its intensive properties should stay the
same. If each copy of an atom receives the same local prediction, doubling the
cell doubles both the sum of the predictions and the atom count, leaving their
mean unchanged.

The extender requests one scalar :math:`a_i` per atom from the architecture.
For a system with :math:`N` contributing atoms, the prediction is

.. math::

    \hat{y} = \frac{1}{N} \sum_{i=1}^{N} a_i .

.. warning::

A property can be intensive even when averaging atomic contributions is
a poor choice of readout. For example, the
:ref:`intensive_gap <extender-intensive_gap>` extender models a band gap
as the difference between the minimum of one set of atomic contributions
and the maximum of another.

If atoms are selected, the mean is taken over the selected atoms in each
system. The system-level training label supervises the atomic predictions
through the mean. Autograd can differentiate this reduction. Requests for
explicit gradient blocks are unsupported.

Training
--------

The example below uses ``mtt::intensive_target`` as a placeholder for a scalar
system-level target defined in your training data. Include ``atomic_baseline``
and ``per_structure_targets`` when the trainer supports them.

.. code-block:: yaml

    architecture:
      training:
        extenders:
          mean_pooling: mtt::intensive_target
        atomic_baseline:
          mtt::intensive_target: 0.0
        per_structure_targets:
          - mtt::intensive_target

The zero atomic baseline keeps the composition model from adding a size-dependent
contribution. Listing the target in ``per_structure_targets`` keeps the trainer
from dividing the prediction and label by the atom count before computing the loss.
"""

from typing_extensions import TypedDict


class Hypers(TypedDict):
    """Hyperparameters for the mean pooling extender."""

    outputs: str
    """Name of the target to predict. It must have sample kind ``"system"``
    and a single scalar property.
    """
