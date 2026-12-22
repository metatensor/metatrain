from collections.abc import Mapping
from typing import Any, Dict, List, Literal, Optional

import pytest
import torch
from metatensor.torch import Labels, TensorMap
from metatomic.torch import (
    AtomisticModel,
    ModelCapabilities,
    ModelMetadata,
    ModelOutput,
    System,
)

from metatrain.scaler import Scaler
from metatrain.utils.abc import ModelInterface
from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.data.atomic_basis_helpers import densify_atomic_basis_dataset_info
from metatrain.utils.data.target_info import (
    get_energy_target_info,
    get_generic_target_info,
)
from metatrain.utils.dtype import dtype_to_str
from metatrain.utils.extenders.helpers import (
    get_default_hypers as get_extender_default_hypers,
)
from metatrain.utils.extenders.helpers import (
    setup_extenders,
)
from metatrain.utils.metadata import merge_metadata
from metatrain.utils.wrapper import MetatrainModel


class Model1(ModelInterface):
    __supported_devices__ = ["cpu", "cuda"]
    __checkpoint_version__ = 1
    __supported_dtypes__ = [torch.float32, torch.float64]
    __default_metadata__ = ModelMetadata(authors=["Some person"])

    def __init__(self, hypers, dataset_info):
        super().__init__(hypers, dataset_info, self.__default_metadata__)

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        raise NotImplementedError()

    def supported_outputs(self) -> Dict[str, TargetInfo]:
        return dict(self.dataset_info.targets)

    def restart(
        self,
        dataset_info: DatasetInfo,
        model_hypers: Optional[Mapping[str, Any]] = None,
    ) -> ModelInterface:
        raise NotImplementedError()

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint: Dict[str, Any],
        context: Literal["restart", "finetune", "export"],
    ) -> ModelInterface:
        raise NotImplementedError()

    def export(
        self,
        metadata: Optional[ModelMetadata] = None,
    ) -> AtomisticModel:

        capabilities = ModelCapabilities(
            outputs={
                k: ModelOutput(sample_kind=target.sample_kind, unit=target.unit)
                for k, target in self.dataset_info.targets.items()
            },
            atomic_types=self.dataset_info.atomic_types,
            interaction_range=int(self.__class__.__name__[-1]),
            length_unit=self.dataset_info.length_unit,
            supported_devices=self.__supported_devices__,
            dtype=dtype_to_str(self.__supported_dtypes__[0]),
        )

        metadata = merge_metadata(self.metadata, metadata)

        return AtomisticModel(self.eval(), metadata, capabilities)

    @staticmethod
    def upgrade_checkpoint(
        checkpoint: Dict["str", Any], version: int | None = None
    ) -> Dict["str", Any]:
        raise NotImplementedError()

    def get_checkpoint(
        self, best_model_state_Dict: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        raise NotImplementedError()


class Model2(Model1):
    __supported_devices__ = ["cuda", "cpu"]
    __checkpoint_version__ = 2
    __supported_dtypes__ = [torch.float32]
    __default_metadata__ = ModelMetadata(authors=["Another person"])


class Model3(Model1):
    __supported_devices__ = ["cpu"]
    __checkpoint_version__ = 3
    __supported_dtypes__ = [torch.float64]
    __default_metadata__ = ModelMetadata(authors=["Yet another person"])


def test_only_core():
    dataset_info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1, 8],
        targets={"energy": get_energy_target_info("energy", {"unit": "eV"})},
    )

    core = Model1({}, dataset_info)

    model = MetatrainModel(
        core=core,
        additive_models=[],
        scaler=None,
        dataset_info=core.dataset_info,
    )

    assert model.core is core
    assert len(model.additive_models) == 0
    assert model.scaler is None
    assert model.dataset_info == core.dataset_info

    # Check that there are no eval transforms
    assert all(len(v) == 0 for v in model._eval_transforms.values())

    # Check that scripting doesn't fail
    torch.jit.script(model)

    # Check that you can export the model.
    extra_metadata = ModelMetadata(name="Cool model")
    atomistic_model = model.export(extra_metadata)

    # Check that the metadata is correct
    metadata = atomistic_model.metadata()
    assert metadata.authors == core.__default_metadata__.authors
    assert metadata.name == "Cool model"

    # Check that the capabilities are correct
    capabilities = atomistic_model.capabilities()
    assert capabilities.atomic_types == core.dataset_info.atomic_types
    assert capabilities.interaction_range == 1
    assert capabilities.supported_devices == core.__supported_devices__
    for output_name, output in capabilities.outputs.items():
        assert output.sample_kind == core.dataset_info.targets[output_name].sample_kind
        assert output.unit == core.dataset_info.targets[output_name].unit


def test_with_additive_and_scaler():
    dataset_info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1, 8],
        targets={"energy": get_energy_target_info("energy", {"unit": "eV"})},
    )
    core = Model1({}, dataset_info=dataset_info)

    additive_models = [
        Model2({}, dataset_info),
        Model3({}, dataset_info),
    ]

    scaler = Scaler({}, dataset_info)

    model = MetatrainModel(
        core=core,
        additive_models=additive_models,
        scaler=scaler,
        dataset_info=core.dataset_info,
    )

    assert model.core is core
    assert len(model.additive_models) == 2
    assert model.additive_models[0] is additive_models[0]
    assert model.additive_models[1] is additive_models[1]
    assert model.scaler is scaler
    assert model.dataset_info == core.dataset_info

    # Check that there are no eval transforms
    assert all(len(v) == 0 for v in model._eval_transforms.values())

    # Check that scripting doesn't fail
    torch.jit.script(model)

    # Check that you can export the model.
    extra_metadata = ModelMetadata(name="Cool model")
    atomistic_model = model.export(extra_metadata)

    # Check that the metadata is correct
    metadata = atomistic_model.metadata()
    assert metadata.authors == core.__default_metadata__.authors
    assert metadata.name == "Cool model"

    # Check that the capabilities are correct
    capabilities = atomistic_model.capabilities()
    assert capabilities.atomic_types == core.dataset_info.atomic_types
    assert capabilities.interaction_range == 3
    assert capabilities.supported_devices == ["cpu"]
    for output_name, output in capabilities.outputs.items():
        assert output.sample_kind == core.dataset_info.targets[output_name].sample_kind
        assert output.unit == core.dataset_info.targets[output_name].unit


@pytest.mark.parametrize(
    "target_change", ["scaler", "additive_0", "additive_1", "return"]
)
def test_with_different_dataset_infos(target_change):

    atomic_basis_target = get_generic_target_info(
        "spherical_atomic_basis",
        {
            "quantity": "",
            "unit": "",
            "type": {
                "spherical": {
                    "irreps": {
                        1: [{"o3_lambda": 0, "o3_sigma": 1}],
                        8: [{"o3_lambda": 0, "o3_sigma": 1}],
                    }
                }
            },
            "num_subtargets": 1,
            "sample_kind": "atom",
        },
    )

    dataset_info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1, 8],
        targets={
            "energy": get_energy_target_info("energy", {"unit": "eV"}),
            "mtt::spherical_atomic_basis": atomic_basis_target,
        },
    )

    dense_dataset_info = densify_atomic_basis_dataset_info(dataset_info)

    core = Model1({}, dataset_info=dense_dataset_info)

    scaler_info = dense_dataset_info if target_change != "scaler" else dataset_info
    scaler = Scaler({}, dataset_info=scaler_info)

    add1_info = scaler_info if target_change != "additive_0" else dataset_info
    add2_info = add1_info if target_change != "additive_1" else dataset_info
    additive_models = [
        Model2({}, dataset_info=add1_info),
        Model3({}, dataset_info=add2_info),
    ]

    wrapper_info = add2_info if target_change != "return" else dataset_info
    model = MetatrainModel(
        core=core,
        additive_models=additive_models,
        scaler=scaler,
        dataset_info=wrapper_info,
    )

    assert model.core is core
    assert len(model.additive_models) == 2
    assert model.additive_models[0] is additive_models[0]
    assert model.additive_models[1] is additive_models[1]
    assert model.scaler is scaler
    assert model.dataset_info != core.dataset_info
    assert model.dataset_info == wrapper_info

    # Check that there is an eval transform at the right point
    for k, v in model._eval_transforms.items():
        if k != f"pre_{target_change}":
            assert len(v) == 0
        else:
            assert v == ["mtt::spherical_atomic_basis"]

    # Check that scripting doesn't fail
    torch.jit.script(model)

    # Check that you can export the model.
    extra_metadata = ModelMetadata(name="Cool model")
    atomistic_model = model.export(extra_metadata)

    # Check that the metadata is correct
    metadata = atomistic_model.metadata()
    assert metadata.authors == core.__default_metadata__.authors
    assert metadata.name == "Cool model"

    # Check that the capabilities are correct
    capabilities = atomistic_model.capabilities()
    assert capabilities.atomic_types == core.dataset_info.atomic_types
    assert capabilities.interaction_range == 3
    assert capabilities.supported_devices == ["cpu"]
    for output_name, output in capabilities.outputs.items():
        assert output.sample_kind == core.dataset_info.targets[output_name].sample_kind
        assert output.unit == core.dataset_info.targets[output_name].unit


def test_with_extenders():
    dataset_info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1, 8],
        targets={"energy": get_energy_target_info("energy", {"unit": "eV"})},
    )

    extender_hypers = {"rename": get_extender_default_hypers("rename")}
    extender_hypers["rename"]["outputs"] = "energy"
    extender_hypers["rename"]["inputs"] = "mtt::some_energy"

    extenders, model_outs = setup_extenders(dataset_info, extender_hypers)

    core_dataset_info = DatasetInfo(
        length_unit=dataset_info.length_unit,
        atomic_types=dataset_info.atomic_types,
        targets=model_outs,
        extra_data=dataset_info.extra_data,
    )

    core = Model1({}, core_dataset_info)

    model = MetatrainModel(
        core=core,
        additive_models=[],
        scaler=None,
        dataset_info=dataset_info,
        extenders=extenders,
    )

    assert model.core is core
    assert len(model.additive_models) == 0
    assert model.scaler is None
    assert model.dataset_info != core.dataset_info

    # Check that there are no eval transforms
    assert all(len(v) == 0 for v in model._eval_transforms.values())

    # Check that scripting doesn't fail
    torch.jit.script(model)

    # Check that you can export the model.
    extra_metadata = ModelMetadata(name="Cool model")
    atomistic_model = model.export(extra_metadata)

    # Check that the metadata is correct
    metadata = atomistic_model.metadata()
    assert metadata.authors == core.__default_metadata__.authors
    assert metadata.name == "Cool model"

    # Check that the capabilities are correct
    capabilities = atomistic_model.capabilities()
    assert capabilities.atomic_types == core.dataset_info.atomic_types
    assert capabilities.interaction_range == 1
    assert capabilities.supported_devices == core.__supported_devices__
    assert len(capabilities.outputs) == 2
    assert set(capabilities.outputs.keys()) == set(["energy", "mtt::some_energy"])
    for output_name, output in capabilities.outputs.items():
        if output_name == "energy":
            target_info = extenders[0].supported_outputs()["energy"]
        elif output_name == "mtt::some_energy":
            target_info = core.dataset_info.targets["mtt::some_energy"]
        else:
            raise ValueError(f"Unexpected output name {output_name}")

        assert output.sample_kind == target_info.sample_kind
        assert output.unit == target_info.unit


class RemoveOutputModel1(Model1):
    def remove_output(self, target_name: str) -> None:
        self.dataset_info.targets.pop(target_name)


def _gap_model(extender_hypers):
    gap_info = {"unit": "eV", "sample_kind": "system"}
    dataset_info = DatasetInfo(
        length_unit="angstrom",
        atomic_types=[1, 8],
        targets={
            "energy": get_energy_target_info("energy", {"unit": "eV"}),
            "mtt::gap_0": get_energy_target_info("mtt::gap_0", gap_info),
            "mtt::gap_1": get_energy_target_info("mtt::gap_1", gap_info),
            "mtt::local": get_generic_target_info(
                "mtt::local",
                {
                    "quantity": "energy",
                    "unit": "eV",
                    "type": "scalar",
                    "num_subtargets": 1,
                    "sample_kind": "atom",
                },
            ),
        },
    )
    extenders, model_outs = setup_extenders(dataset_info, extender_hypers)
    core = RemoveOutputModel1(
        {},
        DatasetInfo(
            length_unit=dataset_info.length_unit,
            atomic_types=dataset_info.atomic_types,
            targets=model_outs,
        ),
    )
    return MetatrainModel(
        core=core,
        additive_models=[],
        scaler=None,
        dataset_info=dataset_info,
        extenders=extenders,
    )


def test_remove_extender_output():
    """Removing an extender output removes the core outputs it needed, and an
    extender without outputs is dropped."""
    hypers = {"intensive_gap": get_extender_default_hypers("intensive_gap")}
    hypers["intensive_gap"]["outputs"] = ["mtt::gap_0", "mtt::gap_1"]
    model = _gap_model(hypers)

    aux = "mtt::extender_aux::intensive_gap::{}::gap_{}"
    model.remove_output("mtt::gap_1")

    assert len(model.extenders) == 1
    assert model.extenders[0].hypers["outputs"] == ["mtt::gap_0"]
    assert set(model.core.supported_outputs()) == {
        "energy",
        "mtt::local",
        aux.format("bottom", 0),
        aux.format("top", 0),
    }
    torch.jit.script(model)

    model.remove_output("mtt::gap_0")

    assert len(model.extenders) == 0
    assert set(model.core.supported_outputs()) == {"energy", "mtt::local"}
    assert set(model.dataset_info.targets) == {"energy", "mtt::local"}
    torch.jit.script(model)
    capabilities = model.export().capabilities()
    assert set(capabilities.outputs) == {"energy", "mtt::local"}


def test_remove_extender_output_keeps_needed_inputs():
    """Inputs that are targets, or that other outputs still use, are kept."""
    hypers = {"intensive_gap": get_extender_default_hypers("intensive_gap")}
    hypers["intensive_gap"]["outputs"] = ["mtt::gap_0", "mtt::gap_1"]
    hypers["intensive_gap"]["inputs"] = [
        {"bottom": "mtt::local", "top": "mtt::top"},
        {"bottom": "mtt::local", "top": "mtt::top"},
    ]
    model = _gap_model(hypers)

    model.remove_output("mtt::gap_1")

    assert set(model.extenders[0].requested_extender_inputs()) == {
        "mtt::local",
        "mtt::top",
    }
    assert set(model.core.supported_outputs()) == {"energy", "mtt::local", "mtt::top"}

    model.remove_output("mtt::gap_0")

    # mtt::local is still a target, mtt::top is not needed anymore
    assert set(model.core.supported_outputs()) == {"energy", "mtt::local"}
