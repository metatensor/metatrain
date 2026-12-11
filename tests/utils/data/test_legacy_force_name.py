import metatensor.torch as mts
import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from omegaconf import DictConfig, OmegaConf

from metatrain.pet import PET
from metatrain.scaler import Scaler
from metatrain.utils.architectures import get_default_hypers
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.legacy_names import (
    LEGACY_NON_CONSERVATIVE_FORCE,
    NON_CONSERVATIVE_FORCE,
    rename_deprecated_target_options,
    upgrade_legacy_non_conservative_force,
)
from metatrain.utils.data.target_info import TargetInfo, get_generic_target_info
from metatrain.utils.io import model_from_checkpoint
from metatrain.utils.wrapper import MetatrainModel


def _force_target(property_name: str) -> TargetInfo:
    block = TensorBlock(
        values=torch.empty((0, 3, 1), dtype=torch.float64),
        samples=Labels(["system", "atom"], torch.empty((0, 2), dtype=torch.int32)),
        components=[Labels(["xyz"], torch.arange(3, dtype=torch.int32).reshape(-1, 1))],
        properties=Labels([property_name], torch.zeros((1, 1), dtype=torch.int32)),
    )
    return TargetInfo(
        layout=TensorMap(keys=Labels.single(), blocks=[block]),
        quantity="force",
        unit="eV/A",
    )


def _scaler_buffer(property_name: str) -> torch.Tensor:
    tensor_map = TensorMap(
        keys=Labels.single(),
        blocks=[
            TensorBlock(
                values=torch.ones((1, 1), dtype=torch.float64),
                samples=Labels(["atomic_type"], torch.tensor([[1]])),
                components=[],
                properties=Labels(
                    [property_name], torch.zeros((1, 1), dtype=torch.int32)
                ),
            )
        ],
    )
    return mts.save_buffer(mts.make_contiguous(tensor_map))


def test_upgrade_renames_property_label_and_scaler_buffer():
    """PET-MAD checkpoints keep the plural property name under the singular key."""
    checkpoint = {
        "model_data": {
            "dataset_info": DatasetInfo(
                length_unit="angstrom",
                atomic_types=[1],
                targets={
                    "non_conservative_force": _force_target(
                        LEGACY_NON_CONSERVATIVE_FORCE
                    ),
                },
            ),
        },
        "model_state_dict": {
            "scaler.non_conservative_force_per_target_scaler_buffer": _scaler_buffer(
                LEGACY_NON_CONSERVATIVE_FORCE
            ),
            "scaler.non_conservative_force_per_property_scaler_buffer": _scaler_buffer(
                LEGACY_NON_CONSERVATIVE_FORCE
            ),
            "scaler.dummy_buffer": torch.zeros(1),
        },
        "best_model_state_dict": {},
    }
    upgrade_legacy_non_conservative_force(checkpoint)

    target = checkpoint["model_data"]["dataset_info"].targets["non_conservative_force"]
    assert target.layout.block().properties.names == ["non_conservative_force"]
    state_dict = checkpoint["model_state_dict"]
    for key in (
        "scaler.non_conservative_force_per_target_scaler_buffer",
        "scaler.non_conservative_force_per_property_scaler_buffer",
    ):
        loaded = mts.load_buffer(state_dict[key])
        assert loaded.block().properties.names == ["non_conservative_force"]
    assert torch.equal(state_dict["scaler.dummy_buffer"], torch.zeros(1))


def test_upgrade_renames_scaler_scale_tables():
    """The scaler keeps its scale tables, labelled like the target, in _extra_state."""
    dataset_info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1],
        targets={
            "non_conservative_force": _force_target(LEGACY_NON_CONSERVATIVE_FORCE)
        },
    )
    scaler = Scaler(get_default_hypers("scaler")["model"], dataset_info)
    checkpoint = scaler.get_checkpoint()
    upgrade_legacy_non_conservative_force(checkpoint)

    loaded = Scaler.load_checkpoint(checkpoint, context="export").model
    for scales in (loaded.scales, loaded.per_target_scales, loaded.per_property_scales):
        assert scales["non_conservative_force"].block().properties.names == [
            "non_conservative_force"
        ]


def test_upgrade_renames_legacy_target_key_and_state_dict_path():
    weight = torch.zeros(1)
    checkpoint = {
        "model_data": {
            "dataset_info": DatasetInfo(
                length_unit="angstrom",
                atomic_types=[1],
                targets={
                    LEGACY_NON_CONSERVATIVE_FORCE: _force_target(
                        LEGACY_NON_CONSERVATIVE_FORCE
                    ),
                },
            ),
        },
        "train_hypers": {
            "loss": {LEGACY_NON_CONSERVATIVE_FORCE: {"weight": 1.0}},
            "per_structure_targets": [],
        },
        "model_state_dict": {
            "backend.node_heads.non_conservative_forces.0.weight": weight,
        },
        "best_model_state_dict": None,
    }
    upgrade_legacy_non_conservative_force(checkpoint)

    targets = checkpoint["model_data"]["dataset_info"].targets
    assert LEGACY_NON_CONSERVATIVE_FORCE not in targets
    assert targets["non_conservative_force"].layout.block().properties.names == [
        "non_conservative_force"
    ]
    assert "non_conservative_force" in checkpoint["train_hypers"]["loss"]
    assert (
        "backend.node_heads.non_conservative_force.0.weight"
        in checkpoint["model_state_dict"]
    )


def test_upgrade_renames_only_legacy_target_path_segments():
    """Keys of targets that only contain the legacy name are left alone."""
    weight = torch.zeros(1)
    checkpoint = {
        "model_data": {
            "dataset_info": DatasetInfo(
                length_unit="angstrom",
                atomic_types=[1],
                targets={
                    "non_conservative_forces/dft": _force_target(
                        LEGACY_NON_CONSERVATIVE_FORCE
                    ),
                    "mtt::non_conservative_forces": _force_target(
                        LEGACY_NON_CONSERVATIVE_FORCE
                    ),
                },
            ),
        },
        "model_state_dict": {
            "node_last_layers.non_conservative_forces.0."
            "non_conservative_forces___0.weight": weight,
            "node_heads.non_conservative_forces/dft.0.weight": weight,
            "node_heads.mtt::non_conservative_forces.0.weight": weight,
            "node_last_layers.mtt::non_conservative_forces.0."
            "mtt::non_conservative_forces___0.weight": weight,
        },
        "best_model_state_dict": None,
    }
    upgrade_legacy_non_conservative_force(checkpoint)

    assert list(checkpoint["model_state_dict"]) == [
        "node_last_layers.non_conservative_force.0.non_conservative_force___0.weight",
        "node_heads.non_conservative_force/dft.0.weight",
        "node_heads.mtt::non_conservative_forces.0.weight",
        "node_last_layers.mtt::non_conservative_forces.0."
        "mtt::non_conservative_forces___0.weight",
    ]
    targets = checkpoint["model_data"]["dataset_info"].targets
    assert set(targets) == {
        "non_conservative_force/dft",
        "mtt::non_conservative_forces",
    }


def test_current_checkpoint_with_force_like_target_name_loads():
    """A checkpoint at the current version is not renamed when it is loaded."""
    target_info = get_generic_target_info(
        "mtt::non_conservative_forces",
        DictConfig(
            {
                "quantity": "force",
                "unit": "eV/A",
                "type": {"cartesian": {"rank": 1}},
                "sample_kind": "atom",
                "num_subtargets": 1,
            }
        ),
    )
    dataset_info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1, 6],
        targets={"mtt::non_conservative_forces": target_info},
    )
    model = MetatrainModel(
        core=PET(get_default_hypers("pet")["model"], dataset_info),
        additive_models=[],
        scaler=None,
        dataset_info=dataset_info,
    )

    loaded = model_from_checkpoint(model.get_checkpoint(), "export")

    for info in (loaded.dataset_info, loaded.core.dataset_info):
        layout = info.targets["mtt::non_conservative_forces"].layout
        assert layout.block().properties.names == [LEGACY_NON_CONSERVATIVE_FORCE]


def test_upgrade_renames_target_keyed_model_hypers():
    # LLPR keeps its ensembles in `hypers`, SOAP-BPNN its heads in `model_hypers`,
    # both keyed by target name
    checkpoint = {
        "model_data": {
            "hypers": {"num_ensemble_members": {LEGACY_NON_CONSERVATIVE_FORCE: 4}},
        },
        "model_state_dict": {},
        "best_model_state_dict": None,
        "wrapped_model_checkpoint": {
            "model_data": {
                "model_hypers": {"heads": {LEGACY_NON_CONSERVATIVE_FORCE: "mlp"}},
            },
        },
    }
    upgrade_legacy_non_conservative_force(checkpoint)

    hypers = checkpoint["model_data"]["hypers"]
    assert hypers["num_ensemble_members"] == {"non_conservative_force": 4}
    wrapped = checkpoint["wrapped_model_checkpoint"]["model_data"]["model_hypers"]
    assert wrapped["heads"] == {"non_conservative_force": "mlp"}


def test_upgrade_leaves_singular_checkpoints_unchanged():
    checkpoint = {
        "model_data": {
            "dataset_info": DatasetInfo(
                length_unit="angstrom",
                atomic_types=[1],
                targets={"energy": _force_target("energy")},
            ),
        },
        "model_state_dict": {"scaler.dummy_buffer": torch.zeros(1)},
        "best_model_state_dict": None,
    }
    upgrade_legacy_non_conservative_force(checkpoint)
    assert checkpoint["model_data"]["dataset_info"].targets[
        "energy"
    ].layout.block().properties.names == ["energy"]


def _renamed_sections(record) -> set[str]:
    return {
        str(w.message).partition(" instead in the ")[2]
        for w in record
        if "target name is deprecated" in str(w.message)
    }


def test_rename_deprecated_target_options():
    """Every option keyed by target name gets the rename of the dataset config."""

    def architecture(name):
        return {
            "training": {
                "loss": {name: {"weight": 0.1}},
                "fixed_scaling_weights": {name: 1.0},
                "atomic_baseline": {name: 0.0},
                "per_structure_targets": [name],
                # targets of the dataset config to targets of the checkpoint
                "finetune": {"inherit_heads": {f"{name}/dft": name}},
            },
            "model": {
                "num_ensemble_members": {name: 4},
                "readout_type": {name: "one-hot"},
                "head_type": {name: "per_block"},
                "heads": {name: "linear"},
            },
        }

    options = OmegaConf.create(architecture(LEGACY_NON_CONSERVATIVE_FORCE))
    with pytest.warns(DeprecationWarning) as record:
        rename_deprecated_target_options(options)

    assert OmegaConf.to_container(options) == architecture(NON_CONSERVATIVE_FORCE)
    assert _renamed_sections(record) == {
        f"'{name}' option"
        for name in [
            "loss",
            "fixed_scaling_weights",
            "atomic_baseline",
            "per_structure_targets",
            "inherit_heads",
            "num_ensemble_members",
            "readout_type",
            "head_type",
            "heads",
        ]
    }


@pytest.mark.parametrize(
    "extender, hypers",
    [
        ("tensor_basis", lambda name: name),
        ("tensor_basis", lambda name: [name, "mtt::dipole"]),
        ("tensor_basis", lambda name: {"outputs": f"{name}/dft"}),
        ("rename", lambda name: {"inputs": [name], "outputs": "mtt::force"}),
    ],
)
def test_rename_deprecated_target_names_in_extenders(extender, hypers):
    """Extender outputs and inputs get the rename, also in the short form."""
    # the inputs of `intensive_gap` name per-atom scalars, and are left alone
    gap = {"outputs": "mtt::gap", "inputs": {"bottom": "mtt::homo", "top": "mtt::lumo"}}
    options = OmegaConf.create(
        {
            "training": {
                "extenders": {
                    extender: hypers(LEGACY_NON_CONSERVATIVE_FORCE),
                    "intensive_gap": gap,
                }
            }
        }
    )
    with pytest.warns(DeprecationWarning) as record:
        rename_deprecated_target_options(options)

    assert OmegaConf.to_container(options["training"]["extenders"]) == {
        extender: hypers(NON_CONSERVATIVE_FORCE),
        "intensive_gap": gap,
    }
    assert _renamed_sections(record) == {f"'{extender}' extender"}
