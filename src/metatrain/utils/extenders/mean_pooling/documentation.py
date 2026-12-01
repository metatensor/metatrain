r"""
Mean pooling
============

Mean pooling is a readout for intensive scalar targets. Repeating a periodic
cell describes the same crystal, so its intensive properties should stay the
same. If each copy of an atom receives the same local prediction, doubling the
cell doubles both the sum of the predictions and the atom count, leaving their
mean unchanged.

Mean pooling supports the ``"atom"`` to ``"system"`` reduction. It takes one
scalar :math:`a_i` per atom and returns one scalar per system with contributing
atoms. Inputs with sample kind ``"atom_pair"`` are unsupported.
For a system with :math:`N` contributing atoms, the prediction is

.. math::

    \hat{y} = \frac{1}{N} \sum_{i=1}^{N} a_i .

If atoms are selected, the mean is taken over the selected atoms in each
system. Systems with no selected atoms have no output sample. The system-level
training label supervises the atomic predictions through the mean. Autograd
can differentiate this reduction. Requests for explicit gradient blocks are
unsupported.

.. warning::

    A property can be intensive even when averaging atomic contributions is
    a poor choice of readout. For example, the
    :ref:`intensive_gap <extender-intensive_gap>` extender models a band gap
    as the difference between the minimum of one set of atomic contributions
    and the maximum of another.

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

To pool several targets with automatically named atomic inputs, use
``mean_pooling: [mtt::target_a, mtt::target_b]``. To name the atomic inputs
explicitly, list them in the same order as the corresponding outputs:

.. code-block:: yaml

    mean_pooling:
      inputs: [mtt::atomic_a, mtt::atomic_b]
      outputs: [mtt::target_a, mtt::target_b]

The extender accepts compatible atomic inputs declared in ``extra_data``.
Setup skips creating a prediction head for such inputs. The caller must
supply their values in the extender's ``inputs`` dictionary at evaluation time.
Declaring ``extra_data`` in the training YAML alone leaves the values in the
dataset batch. The standard model wrapper does not forward them to extenders.

Use distinct input names when extenders need different sample kinds or units.
Sharing an input across those extenders is unsupported and can change what
the model is asked to return at evaluation time.

For compatible consumers of the same undeclared atomic input, the first
extender set up supplies the input layout to the model. For example,
``mean_pooling`` may infer property labels from its target that ``rename`` then
passes through. Use distinct input names or declare the shared input as an
atomic dataset target with metadata compatible with every consumer.
Order-independent input inference is a follow-up.

If you also request an input as a system-level output, evaluate it separately
from the corresponding pooled output. The pooled output requires atom-level
values for that input.
"""

from typing import Optional

from typing_extensions import TypedDict


class Hypers(TypedDict):
    """Hyperparameters for the mean pooling extender."""

    inputs: Optional[str | list[str]] = None
    """Atomic input names, paired with outputs in the same order.

    If omitted, each output gets an input named
    ``mtt::extender_aux::mean_pooling::<output suffix>``.
    """

    outputs: str | list[str]
    """One or more system-level target names, each with a single scalar property."""
