import metatensor.torch as mts
import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput

from metatrain.utils.extenders.helpers import (
    get_default_hypers,
    setup_extenders,
)
from metatrain.utils.extenders.testing.checkpoints import CheckpointTests
from metatrain.utils.extenders.testing.extender import ExtenderTests
from metatrain.utils.extenders.testing.inputs import InputTests
from metatrain.utils.extenders.testing.output import OutputTests
from metatrain.utils.extenders.testing.torchscript import TorchscriptTests


class MeanPoolingTests(ExtenderTests):
    extender = "mean_pooling"

    @pytest.fixture
    def hypers(self):
        hypers = get_default_hypers(self.extender)
        hypers["outputs"] = "mtt::energy"
        return hypers

    def build_hypers(self, input, output):
        hypers = get_default_hypers(self.extender)
        if input is None:
            output_name = output["energy"]
            output_suffix = output_name.replace("mtt::", "")
            input_name = f"mtt::extender_aux::mean_pooling::{output_suffix}"
            return {**hypers, "outputs": output_name}, [input_name], [output_name]
        elif output is None:
            ...
        else:
            input_name = input["local_energy"]
            output_name = output["energy"]
            return (
                {
                    **hypers,
                    "inputs": input_name,
                    "outputs": output_name,
                },
                [input_name],
                [output_name],
            )


class TestTorchscript(TorchscriptTests, MeanPoolingTests): ...


class TestInputs(InputTests, MeanPoolingTests):
    @pytest.mark.parametrize("source", ["targets", "extra_data"])
    def test_incompatible_input(
        self, hypers, source, dataset_info, targets, extra_data
    ):

        if source == "targets":
            in_name = targets["local_energies"]
        else:
            in_name = extra_data["local_energies"]

        out_name = targets["energy"]
        hypers = {self.extender: {"inputs": in_name, "outputs": out_name}}
        with pytest.raises(ValueError, match=f"Incompatible layout.*{in_name}"):
            setup_extenders(dataset_info, hypers)

    @pytest.mark.parametrize("source", ["targets", "extra_data"])
    def test_atom_pair_input_is_rejected(
        self, dataset_info, source, extra_data, targets
    ):
        if source == "targets":
            in_name = targets["atom_pair_energy"]
        else:
            in_name = extra_data["atom_pair_energy"]

        out_name = targets["energy"]

        options = {self.extender: {"inputs": in_name, "outputs": out_name}}
        with pytest.raises(
            ValueError,
            match=f"atom-to-system pooling.*'{in_name}'.*sample kind 'atom_pair'",
        ):
            setup_extenders(dataset_info, options)


class TestOutputs(OutputTests, MeanPoolingTests):
    def test_output(self, dataset_info, n_systems, extra_data, targets, dtype, device):
        inputs, outputs = self.check_output(
            dataset_info, n_systems, extra_data, targets, dtype=dtype, device=device
        )
        atomic_input = list(inputs.values())[0]
        pooled = list(outputs.values())[0]

        mean = mts.mean_over_samples(atomic_input, "atom")

        torch.testing.assert_close(mean.block().values, pooled.block().values)

    @pytest.mark.parametrize(
        "selected_atoms, expected_systems, expected_values",
        [
            (None, [[0], [1]], [[3.0], [9.0]]),
            ([[0, 1], [1, 0]], [[0], [1]], [[4.0], [9.0]]),
            ([[1, 0]], [[1]], [[9.0]]),
        ],
    )
    def test_selected_atoms(
        self,
        dataset_info,
        targets,
        extra_data,
        selected_atoms,
        expected_systems,
        expected_values,
    ):
        name = extra_data["local_energy"]
        output_name = targets["energy"]
        atomic = dataset_info.extra_data[name]
        options = {self.extender: {"inputs": name, "outputs": output_name}}

        (pool,), _ = setup_extenders(dataset_info, options)

        block = TensorBlock(
            torch.tensor([[2.0], [9.0], [4.0]]),
            Labels(["system", "atom"], torch.tensor([[0, 0], [1, 0], [0, 1]])),
            [],
            atomic.layout.block().properties,
        )
        selection = None
        if selected_atoms is not None:
            selection = Labels(["system", "atom"], torch.tensor(selected_atoms))

        result = pool(
            [],
            {output_name: ModelOutput(sample_kind="system")},
            {name: TensorMap(atomic.layout.keys, [block])},
            selection,
        )[output_name].block()
        assert result.samples == Labels("system", torch.tensor(expected_systems))
        assert (
            result.properties
            == dataset_info.targets[output_name].layout.block().properties
        )
        torch.testing.assert_close(result.values, torch.tensor(expected_values))


class TestCheckpoints(CheckpointTests, MeanPoolingTests): ...
