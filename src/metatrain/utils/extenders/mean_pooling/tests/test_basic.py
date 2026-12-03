import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput

from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import get_generic_target_info
from metatrain.utils.extenders import get_extender_hypers_sanitizer
from metatrain.utils.extenders.helpers import UnavailableOutputError, setup_extenders
from metatrain.utils.extenders.testing.extender import ExtenderTests
from metatrain.utils.extenders.testing.inputs import InputTests
from metatrain.utils.extenders.testing.output import OutputTests
from metatrain.utils.extenders.testing.torchscript import TorchscriptTests


TARGET = "mtt::intensive_target"
INPUT = "mtt::extender_aux::mean_pooling::intensive_target"


def intensive_target_info(
    sample_kind, num_subtargets=1, description="", unit="", name=TARGET, quantity=""
):
    return get_generic_target_info(
        name,
        {
            "type": "scalar",
            "quantity": quantity,
            "unit": unit,
            "sample_kind": sample_kind,
            "num_subtargets": num_subtargets,
            "description": description,
        },
    )


class MeanPoolingTests(ExtenderTests):
    extender = "mean_pooling"

    @pytest.fixture
    def hypers(self):
        return get_extender_hypers_sanitizer(self.extender)(TARGET)

    @pytest.fixture
    def dataset_info(self):
        return DatasetInfo("angstrom", [1], {TARGET: intensive_target_info("system")})

    @pytest.fixture
    def targets(self):
        return {"intensive_target": TARGET}

    def build_hypers(self, input, output):
        # The single configurable name is the system output.
        assert input is None
        name = output["intensive_target"]
        return {"outputs": name}, [INPUT], [name]


class TestTorchscript(TorchscriptTests, MeanPoolingTests):
    def test_checkpoint_round_trip(self, hypers, dataset_info, tmp_path):
        pool = self.extender_cls(hypers, dataset_info)
        restored = self.extender_cls.load_checkpoint(pool.get_checkpoint(), "export")
        path = tmp_path / "extender.pt"
        torch.jit.script(restored).save(str(path))
        module = torch.jit.load(str(path))
        atomic = pool.requested_extender_inputs()[INPUT]
        block = TensorBlock(
            torch.tensor([[2.0], [4.0]]),
            Labels(["system", "atom"], torch.tensor([[0, 0], [0, 1]])),
            [],
            atomic.layout.block().properties,
        )
        result = module(
            [],
            {TARGET: ModelOutput(sample_kind="system")},
            {INPUT: TensorMap(atomic.layout.keys, [block])},
        )
        torch.testing.assert_close(result[TARGET].block().values, torch.tensor([[3.0]]))


class TestInputs(InputTests, MeanPoolingTests):
    def test_requires_an_input_name_for_each_output(self, dataset_info):
        other = "mtt::other_intensive_target"
        dataset_info.targets[other] = intensive_target_info("system", name=other)
        options = {self.extender: {"inputs": INPUT, "outputs": [TARGET, other]}}
        with pytest.raises(ValueError, match="got 1 inputs and 2 outputs"):
            setup_extenders(dataset_info, options)

    def test_shared_input_with_equivalent_units(self, dataset_info):
        other = "mtt::other_intensive_target"
        dataset_info.targets[TARGET] = intensive_target_info("system", unit="A")
        dataset_info.targets[other] = intensive_target_info(
            "system", unit="angstrom", name=other
        )
        pool = self.extender_cls(
            {"inputs": [INPUT, INPUT], "outputs": [TARGET, other]}, dataset_info
        )
        assert set(pool.requested_extender_inputs()) == {INPUT}
        assert set(pool.supported_outputs()) == {TARGET, other}

    def test_requested_atomic_scalar(self, hypers, dataset_info):
        target = intensive_target_info("system", unit="angstrom", quantity="length")
        dataset_info.targets[TARGET] = target
        pool = self.extender_cls(hypers, dataset_info)
        assert pool.requested_extender_inputs({}) == {}
        atomic = pool.requested_extender_inputs({TARGET: ModelOutput()})[INPUT]
        assert atomic.sample_kind == "atom"
        assert atomic.quantity == target.quantity
        assert atomic.unit == target.unit
        assert atomic.layout.block().properties == target.layout.block().properties

    def test_output_and_specific_input(self, hypers):
        atomic = intensive_target_info(
            "atom", description="Learned atomic contribution"
        )
        targets = {TARGET: intensive_target_info("system"), INPUT: atomic}
        pool = self.extender_cls(hypers, DatasetInfo("angstrom", [1], targets))
        assert pool.requested_extender_inputs()[INPUT] is atomic

        targets[INPUT] = intensive_target_info("atom", num_subtargets=2)
        with pytest.raises(ValueError, match="Incompatible layout"):
            self.extender_cls(hypers, DatasetInfo("angstrom", [1], targets))

    @pytest.mark.parametrize(
        "selected_atoms, expected_systems, expected_values",
        [
            (None, [[0], [1]], [[3.0], [9.0]]),
            ([[0, 1], [1, 0]], [[0], [1]], [[4.0], [9.0]]),
            ([[1, 0]], [[1]], [[9.0]]),
        ],
    )
    def test_output_and_extradata_input(
        self, dataset_info, selected_atoms, expected_systems, expected_values
    ):
        name = "mtt::supplied_atomic_value"
        atomic = intensive_target_info("atom", name=name)
        dataset_info.extra_data[name] = atomic
        options = {self.extender: {"inputs": name, "outputs": TARGET}}
        (pool,), model_outputs = setup_extenders(dataset_info, options)
        assert model_outputs == {}
        assert pool.requested_extender_inputs()[name] is atomic

        block = TensorBlock(
            torch.tensor([[2.0], [9.0], [4.0]]),
            Labels(["system", "atom"], torch.tensor([[0, 0], [1, 0], [0, 1]])),
            [],
            atomic.layout.block().properties,
        )
        selection = None
        if selected_atoms is not None:
            selection = Labels(["system", "atom"], torch.tensor(selected_atoms))
        result = torch.jit.script(pool)(
            [],
            {TARGET: ModelOutput(sample_kind="system")},
            {name: TensorMap(atomic.layout.keys, [block])},
            selection,
        )[TARGET].block()
        assert result.samples == Labels("system", torch.tensor(expected_systems))
        assert (
            result.properties == dataset_info.targets[TARGET].layout.block().properties
        )
        torch.testing.assert_close(result.values, torch.tensor(expected_values))

    def test_incompatible_extradata_input(self, hypers):
        dataset = DatasetInfo(
            "angstrom",
            [1],
            {TARGET: intensive_target_info("system")},
            {INPUT: intensive_target_info("atom", num_subtargets=2)},
        )
        with pytest.raises(ValueError, match=f"Incompatible layout.*{INPUT}"):
            setup_extenders(dataset, {self.extender: hypers})

    @pytest.mark.parametrize("source", ["targets", "extra_data"])
    def test_atom_pair_input_metadata_is_rejected(self, dataset_info, source):
        name = "mtt::pair_value"
        getattr(dataset_info, source)[name] = intensive_target_info(
            "atom_pair", name=name
        )
        options = {self.extender: {"inputs": name, "outputs": TARGET}}
        with pytest.raises(
            ValueError,
            match=f"atom-to-system pooling.*'{name}'.*sample kind 'atom_pair'",
        ):
            setup_extenders(dataset_info, options)

    def test_target_layout(self, hypers):
        with pytest.raises(UnavailableOutputError, match="Missing"):
            self.extender_cls(hypers, DatasetInfo("angstrom", [1], {}))
        for info in (
            intensive_target_info("atom"),
            intensive_target_info("system", num_subtargets=2),
        ):
            with pytest.raises(ValueError, match="single scalar"):
                self.extender_cls(hypers, DatasetInfo("angstrom", [1], {TARGET: info}))


class TestOutputs(OutputTests, MeanPoolingTests):
    @pytest.mark.parametrize(
        "sample_kind, num_subtargets, message",
        [
            ("system", 1, "must have sample kind 'atom'"),
            ("atom_pair", 1, "atom-to-system pooling.*first_atom.*second_atom"),
            ("atom", 2, "must have one scalar property"),
        ],
    )
    def test_rejects_incompatible_input_values(
        self, hypers, dataset_info, sample_kind, num_subtargets, message
    ):
        pool = torch.jit.script(self.extender_cls(hypers, dataset_info))
        layout = intensive_target_info(sample_kind, num_subtargets).layout
        with pytest.raises(torch.jit.Error, match=message):
            pool([], {TARGET: ModelOutput(sample_kind="system")}, {INPUT: layout})

    def test_output(self, hypers, dataset_info, dtype, device):
        pool = self.extender_cls(hypers, dataset_info).to(dtype=dtype, device=device)
        target = dataset_info.targets[TARGET].layout.to(dtype=dtype, device=device)
        # Selected atoms are interleaved across two unequal-size groups.
        samples = Labels(
            ["system", "atom"],
            torch.tensor([[1, 4], [0, 2], [1, 0], [1, 2]], device=device),
        )
        values = torch.tensor(
            [[1.0], [8.0], [2.0], [9.0]], dtype=dtype, device=device, requires_grad=True
        )
        block = TensorBlock(values, samples, [], target.block().properties)
        result = pool(
            [],
            {TARGET: ModelOutput(sample_kind="system")},
            {INPUT: TensorMap(target.keys, [block])},
            samples,
        )
        pooled = result[TARGET].block()
        assert result[TARGET].keys == target.keys
        assert pooled.samples == Labels.range("system", 2).to(device)
        assert pooled.properties == target.block().properties
        torch.testing.assert_close(pooled.values, values.new_tensor([[8.0], [4.0]]))
        pooled.values.sum().backward()
        torch.testing.assert_close(
            values.grad, values.new_tensor([[1 / 3], [1.0], [1 / 3], [1 / 3]])
        )

    def test_unsupported_requests(self, hypers, dataset_info):
        pool = self.extender_cls(hypers, dataset_info)
        with pytest.raises(ValueError, match="system-level"):
            pool([], {TARGET: ModelOutput(sample_kind="atom")}, {})
        with pytest.raises(ValueError, match="explicit gradients"):
            request = ModelOutput(
                sample_kind="system", explicit_gradients=["positions"]
            )
            pool([], {TARGET: request}, {})

    @pytest.mark.parametrize("explicit_inputs", [False, True])
    def test_multiple_outputs(self, dataset_info, explicit_inputs):
        other_target = "mtt::other_intensive_target"
        dataset_info.targets[other_target] = intensive_target_info(
            "system", name=other_target
        )
        output_names = [TARGET, other_target]
        if explicit_inputs:
            input_names = ["mtt::atomic_value", "mtt::other_atomic_value"]
            dataset_info.targets.update(
                {name: intensive_target_info("atom", name=name) for name in input_names}
            )
            hypers = {"inputs": input_names, "outputs": output_names}
        else:
            input_names = [
                INPUT,
                "mtt::extender_aux::mean_pooling::other_intensive_target",
            ]
            hypers = get_extender_hypers_sanitizer(self.extender)(output_names)

        (pool,), model_outputs = setup_extenders(dataset_info, {self.extender: hypers})
        assert set(model_outputs) == set(input_names)
        assert set(pool.supported_outputs()) == set(output_names)

        outputs = {name: ModelOutput(sample_kind="system") for name in output_names}
        inputs = {}
        for name, values in zip(
            input_names, ([[2.0], [4.0]], [[6.0], [10.0]]), strict=True
        ):
            layout = pool.requested_extender_inputs()[name].layout
            block = TensorBlock(
                torch.tensor(values),
                Labels(["system", "atom"], torch.tensor([[0, 0], [0, 1]])),
                [],
                layout.block().properties,
            )
            inputs[name] = TensorMap(layout.keys, [block])

        module = torch.jit.script(pool)
        result = module([], outputs, inputs)
        assert set(result) == set(output_names)
        for name in output_names:
            assert (
                result[name].block().properties
                == dataset_info.targets[name].layout.block().properties
            )
        torch.testing.assert_close(result[TARGET].block().values, torch.tensor([[3.0]]))
        torch.testing.assert_close(
            result[other_target].block().values, torch.tensor([[8.0]])
        )

        request = {other_target: outputs[other_target]}
        other_input = input_names[1]
        assert set(pool.requested_extender_inputs(request)) == {other_input}
        result = module([], request, {other_input: inputs[other_input]})
        assert set(result) == {other_target}
        torch.testing.assert_close(
            result[other_target].block().values, torch.tensor([[8.0]])
        )
