"""
Tensor basis
============

Provides a tensor basis in which to predict spherical tensor targets,
following the approach described in this work :footcite:p:`domina2025representing`.

This extender creates a basis for each target and each angular channel
(``o3_lambda`` block) of the outputs. Then it asks for invariant
coefficients to apply to the basis to produce the target. By using
this extender one can:

- **Use an architecture that produces only scalar outputs**, and still be
  able to predict tensorial targets.
- **Reduce the cost of equivariant models** by asking them to produce only
  scalar outputs, and then use this extender to access the angular momentum
  channels of the target.

Both spherical and Cartesian targets of rank 1 and 2 are supported. Cartesian
targets are predicted through their spherical components and converted back.
When the target is a non-conservative stress (``non_conservative_stress`` or
``non_conservative_stress/<variant>``), the extender also symmetrizes it and
divides it by the cell volume.

{{SECTION_INSTALLATION}}

{{SECTION_EXTENDER_HYPERS}}

with the following definitions needed to fully understand some of the parameters:

.. autoclass:: {{extender_path}}.documentation.SOAPConfig
    :members:
    :undoc-members:

.. autoclass:: {{extender_path}}.documentation.SOAPCutoffConfig
    :members:
    :undoc-members:

"""

from typing import Optional

from typing_extensions import TypedDict

from metatrain.utils.hypers import init_with_defaults


class SOAPCutoffConfig(TypedDict):
    """Cutoff configuration for the spherical expansions."""

    radius: float = 5.0
    """Cutoff radius of the atomic environments, in the position units of the
    dataset."""
    width: float = 0.5
    """Width of the smooth switching function applied before the cutoff."""


class SOAPConfig(TypedDict):
    """Configuration for the spherical expansions used to build the basis."""

    max_radial: int = 7
    """Maximum radial channels of the spherical expansions."""
    cutoff: SOAPCutoffConfig = init_with_defaults(SOAPCutoffConfig)
    """Determines the cutoff routine of the atomic environment."""


class Hypers(TypedDict):
    """
    Hyperparameters for the tensor basis extender.
    """

    soap: SOAPConfig = init_with_defaults(SOAPConfig)
    """Hyperparameters used to compute the spherical expansions from
    which the vector basis will be built. Higher angular momentum
    channels are built by augmenting the order of the vector basis."""

    add_lambda_basis: bool = True
    """Whether to add a contracted spherical expansion of the same angular order
    as the target to the basis, for targets with ``o3_lambda > 1``."""

    inputs: Optional[str | list] = None
    """
    Name or names of the targets to use as invariant coefficients
    to apply to the tensor basis.

    If ``None``, they will be set as
    ``mtt::extender_aux::tensor_basis::{output_name.replace('mtt::', '')}``
    for each output name.
    """

    outputs: Optional[str | list] = None
    """
    Name or names of the targets to predict through a tensor basis.

    A separate tensor basis will be built for each target.
    """
