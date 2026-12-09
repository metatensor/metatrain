import copy

import pytest
import torch
from metatomic.torch import ModelOutput, System

from metatrain.soap_bpnn import SoapBpnn
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import get_energy_target_info
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from . import MODEL_HYPERS


def _make_hypers(legacy: bool) -> dict:
    hypers = copy.deepcopy(MODEL_HYPERS)
    hypers["legacy"] = legacy
    hypers["soap"]["max_angular"] = 2
    hypers["soap"]["max_radial"] = 2
    hypers["bpnn"]["num_neurons_per_layer"] = 4
    hypers["bpnn"]["num_hidden_layers"] = 1
    return hypers


def _make_system(model: SoapBpnn) -> System:
    system = System(
        types=torch.tensor([6, 6]),
        positions=torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
        cell=2.0 * torch.eye(3),
        pbc=torch.tensor([True, True, True]),
    )
    return get_system_with_neighbor_lists(system, model.requested_neighbor_lists())


@pytest.mark.parametrize("legacy", [True, False])
def test_scalar_output(legacy):
    """Tests scalar energy prediction for both legacy and modern paths."""
    hypers = _make_hypers(legacy)
    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[6],
        targets={"energy": get_energy_target_info("energy", {"unit": "eV"})},
    )
    model = SoapBpnn(hypers, dataset_info)
    system = _make_system(model)
    output = model(
        [system],
        {"energy": ModelOutput(unit="eV", sample_kind="system")},
    )
    values = output["energy"].block().values
    assert values.shape == (1, 1)


def test_mlp_head():
    """
    Tests scalar prediction with an MLP head (legacy only, MLPHeadMap is per-species).
    """
    hypers = _make_hypers(legacy=True)
    hypers["heads"] = {"energy": "mlp"}
    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[6],
        targets={"energy": get_energy_target_info("energy", {"unit": "eV"})},
    )
    model = SoapBpnn(hypers, dataset_info)
    system = _make_system(model)
    output = model(
        [system],
        {"energy": ModelOutput(unit="eV", sample_kind="system")},
    )
    values = output["energy"].block().values
    assert values.shape == (1, 1)
