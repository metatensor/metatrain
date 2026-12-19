import copy
from pathlib import Path

import metatensor.torch as mts
import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System

from metatrain.pet import Trainer
from metatrain.utils.atomic_basis.basis import load_element_basis
from metatrain.utils.data import DatasetInfo, get_dataset
from metatrain.utils.data.atomic_basis_helpers import (
    get_prepare_atomic_basis_targets_transform,
)
from metatrain.utils.data.writers import DiskDatasetWriter
from metatrain.utils.hypers import init_with_defaults
from metatrain.utils.loss import FieldMSELoss, LossSpecification
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from . import DEFAULT_HYPERS, MODEL_HYPERS


AUX_BASIS = str(Path(__file__).parents[4] / "tests/resources/atomic_basis/basis.json")
TARGET = "mtt::density"


def _irreps(atomic_number):
    offsets = load_element_basis(AUX_BASIS, atomic_number).offsets
    return [
        {"o3_lambda": angular, "o3_sigma": 1, "num": len(set(o.tolist()))}
        for angular, o in sorted(offsets.items())
    ]


def _water_dataset():
    generator = torch.Generator().manual_seed(0)
    writer = DiskDatasetWriter("dataset.zip")
    systems = []
    for _ in range(4):
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.76, 0.59], [0.0, -0.76, 0.59]],
            dtype=torch.float64,
        )
        system = System(
            types=torch.tensor([8, 1, 1]),
            positions=positions
            + 0.1 * torch.randn(3, 3, generator=generator, dtype=torch.float64),
            cell=torch.zeros(3, 3, dtype=torch.float64),
            pbc=torch.tensor([False, False, False]),
        )
        keys, blocks = [], []
        for atomic_number, atoms in ((1, [1, 2]), (8, [0])):
            for irrep in _irreps(atomic_number):
                angular, n = irrep["o3_lambda"], irrep["num"]
                keys.append([angular, 1, atomic_number])
                blocks.append(
                    TensorBlock(
                        # a different spread for each type, so that the scales differ
                        values=atomic_number
                        * torch.randn(
                            len(atoms),
                            2 * angular + 1,
                            n,
                            generator=generator,
                            dtype=torch.float64,
                        ),
                        samples=Labels(
                            ["system", "atom"], torch.tensor([[0, a] for a in atoms])
                        ),
                        components=[
                            Labels(
                                ["o3_mu"], torch.arange(-angular, angular + 1)[:, None]
                            )
                        ],
                        properties=Labels(["n"], torch.arange(n)[:, None]),
                    )
                )
        target = TensorMap(
            Labels(["o3_lambda", "o3_sigma", "atom_type"], torch.tensor(keys)), blocks
        )
        writer.write([system], {TARGET: target})
        systems.append(system)
    writer.finish()
    return systems


class _NoScaler:
    def apply_scales(self, systems, targets, **kwargs):
        return targets


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_validation_loss_is_the_physical_error(device, tmp_path, monkeypatch):
    """Check that the validation loss is the field error of the trained model."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.chdir(tmp_path)
    systems = _water_dataset()
    irreps = {atomic_number: _irreps(atomic_number) for atomic_number in (1, 8)}
    dataset, target_info, extra_data_info = get_dataset(
        {
            "systems": {"read_from": "dataset.zip"},
            "targets": {
                TARGET: {
                    "quantity": "",
                    "unit": "",
                    "read_from": "dataset.zip",
                    "type": {"spherical": {"irreps": irreps}},
                    "sample_kind": "atom",
                    "num_subtargets": 1,
                }
            },
        }
    )
    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[1, 8],
        targets=target_info,
        extra_data=extra_data_info,
    )

    loss = init_with_defaults(LossSpecification)
    loss.update({"type": "field_mse", "metric": "coulomb", "aux_basis": AUX_BASIS})
    hypers = copy.deepcopy(DEFAULT_HYPERS)
    hypers["training"].update(
        num_epochs=1,
        batch_size=len(systems),
        num_workers=0,
        best_model_metric="loss",
        loss={TARGET: loss},
    )
    trainer = Trainer(hypers["training"])
    model = trainer.setup(MODEL_HYPERS, dataset_info)
    trainer.train(
        model=model,
        dtype=torch.float32,
        devices=[torch.device(device)],
        train_datasets=[dataset],
        val_datasets=[dataset],
        checkpoint_dir=".",
    )

    nl_systems = [
        get_system_with_neighbor_lists(
            system.to(torch.float32), model.requested_neighbor_lists()
        )
        for system in systems
    ]
    model.to("cpu").eval()
    with torch.no_grad():
        prediction = model(nl_systems, {TARGET: ModelOutput(sample_kind="atom")})
    target = mts.join(
        [dataset[i][TARGET] for i in range(len(systems))],
        axis="samples",
        different_keys="union",
    ).to(torch.float32)
    index = mts.join(
        [dataset[i]["mtt::aux::system_index"] for i in range(len(systems))],
        axis="samples",
    )
    prepare, _ = get_prepare_atomic_basis_targets_transform(
        dataset_info, model.internal_dataset_info()
    )
    extra = {"mtt::aux::system_index": index}
    target = prepare(nl_systems, {TARGET: target}, extra)[1][TARGET]
    prediction = prepare(nl_systems, prediction, extra)[1]
    error = FieldMSELoss(
        TARGET,
        None,
        1.0,
        "mean",
        aux_basis=AUX_BASIS,
        metric="coulomb",
        scaler=_NoScaler(),
        length_unit="angstrom",
    ).compute(prediction, {TARGET: target}, systems=nl_systems)
    assert abs(float(error) - trainer.best_metric) < 1e-4 * float(error)
