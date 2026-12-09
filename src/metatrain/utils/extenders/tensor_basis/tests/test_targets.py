import metatensor.torch as mts
import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System

from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.data.atomic_basis_helpers import densify_atomic_basis_dataset_info
from metatrain.utils.data.target_info import get_generic_target_info
from metatrain.utils.extenders.helpers import get_default_hypers
from metatrain.utils.extenders.tensor_basis import TensorBasis
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists


def _cartesian_target(name: str, rank: int) -> TargetInfo:
    return get_generic_target_info(
        name,
        {
            "quantity": "",
            "unit": "",
            "type": {"cartesian": {"rank": rank}},
            "num_subtargets": 2,
            "sample_kind": "atom",
        },
    )


def _predict(extender, positions, cell, types, coefficients):
    system = System(
        types=types,
        positions=positions,
        cell=cell,
        pbc=torch.tensor([True, True, True]),
    )
    system = get_system_with_neighbor_lists(system, extender.requested_neighbor_lists())
    atoms = torch.arange(len(types), dtype=torch.int32)
    samples = Labels(["system", "atom"], torch.stack([0 * atoms, atoms], dim=1))
    inputs = {
        name: TensorMap(
            Labels.single(),
            [
                TensorBlock(
                    values=values,
                    samples=samples,
                    components=[],
                    properties=Labels.range("property", values.shape[-1]),
                )
            ],
        )
        for name, values in coefficients.items()
    }
    outputs = {name: ModelOutput(sample_kind="atom") for name in extender.out_targets}
    return torch.jit.script(extender)([system], outputs, inputs)


@pytest.mark.parametrize("add_lambda_basis", [True, False])
def test_cartesian_targets(add_lambda_basis):
    """Check O(3) equivariance of Cartesian targets, and the processing of
    ``non_conservative_stress``, in torchscript mode."""
    targets = {
        "mtt::dipole": _cartesian_target("mtt::dipole", 1),
        "mtt::rank2": _cartesian_target("mtt::rank2", 2),
        "non_conservative_stress/pbe": _cartesian_target(
            "non_conservative_stress/pbe", 2
        ),
    }
    dataset_info = DatasetInfo(
        length_unit="Angstrom", atomic_types=[1, 6, 8], targets=targets
    )
    hypers = get_default_hypers("tensor_basis")
    hypers["outputs"] = list(targets)
    hypers["soap"]["max_radial"] = 2
    hypers["add_lambda_basis"] = add_lambda_basis
    extender = TensorBasis(hypers, dataset_info).to(torch.float64)
    extender.basis_calculators["non_conservative_stress/pbe"].load_state_dict(
        extender.basis_calculators["mtt::rank2"].state_dict()
    )

    torch.manual_seed(0)
    types = torch.tensor([1, 6, 8, 1, 6])
    positions = 3.0 * torch.rand(len(types), 3, dtype=torch.float64)
    cell = 3.0 * torch.eye(3, dtype=torch.float64) + 0.3 * torch.rand(
        3, 3, dtype=torch.float64
    )
    coefficients = {
        name: torch.randn(
            len(types), len(info.layout.block().properties), dtype=torch.float64
        )
        for name, info in extender.requested_extender_inputs().items()
    }
    coefficients["mtt::extender_aux::tensor_basis::non_conservative_stress/pbe"] = (
        coefficients["mtt::extender_aux::tensor_basis::rank2"]
    )

    output = _predict(extender, positions, cell, types, coefficients)

    tensor = output["mtt::rank2"].block().values
    stress = output["non_conservative_stress/pbe"].block().values
    reference = (tensor + tensor.transpose(1, 2)) / 2 / torch.abs(torch.det(cell))
    torch.testing.assert_close(stress, reference)

    R = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0]
    R = R * torch.det(R)
    for rotation in [R, -R]:
        rotated = _predict(
            extender, positions @ rotation.T, cell @ rotation.T, types, coefficients
        )

        torch.testing.assert_close(
            rotated["mtt::dipole"].block().values,
            torch.einsum("ij,sjp->sip", rotation, output["mtt::dipole"].block().values),
        )
        torch.testing.assert_close(
            rotated["mtt::rank2"].block().values,
            torch.einsum("ik,jl,sklp->sijp", rotation, rotation, tensor),
        )


def test_atomic_basis_target():
    """Check that an atomic-basis target, densified as done by the trainers, is
    predicted with the dense layout."""
    target = get_generic_target_info(
        "mtt::density",
        {
            "quantity": "",
            "unit": "",
            "type": {
                "spherical": {
                    "irreps": {
                        1: [
                            {"num": 2, "o3_lambda": 0, "o3_sigma": 1},
                            {"num": 1, "o3_lambda": 1, "o3_sigma": 1},
                        ],
                        8: [
                            {"num": 3, "o3_lambda": 0, "o3_sigma": 1},
                            {"num": 1, "o3_lambda": 2, "o3_sigma": 1},
                        ],
                    }
                }
            },
            "num_subtargets": 1,
            "sample_kind": "atom",
        },
    )
    dataset_info = densify_atomic_basis_dataset_info(
        DatasetInfo(
            length_unit="Angstrom",
            atomic_types=[1, 8],
            targets={"mtt::density": target},
        )
    )
    hypers = get_default_hypers("tensor_basis")
    hypers["outputs"] = "mtt::density"
    hypers["soap"]["max_radial"] = 2
    extender = TensorBasis(hypers, dataset_info).to(torch.float64)

    torch.manual_seed(0)
    types = torch.tensor([1, 8, 1, 8])
    positions = 3.0 * torch.rand(len(types), 3, dtype=torch.float64)
    cell = 3.0 * torch.eye(3, dtype=torch.float64)
    coefficients = {
        name: torch.randn(
            len(types), len(info.layout.block().properties), dtype=torch.float64
        )
        for name, info in extender.requested_extender_inputs().items()
    }

    output = _predict(extender, positions, cell, types, coefficients)
    assert mts.equal_metadata(
        output["mtt::density"],
        dataset_info.targets["mtt::density"].layout,
        check=["components", "properties"],
    )
