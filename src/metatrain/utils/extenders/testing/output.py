import pytest
import torch
from metatensor.torch import Labels, TensorMap
from metatomic.torch import ModelOutput, System

from metatrain.utils.data import DatasetInfo
from metatrain.utils.neighbor_lists import (
    get_requested_neighbor_lists,
    get_system_with_neighbor_lists,
)

from .extender import ExtenderTests, get_atom_samples


class OutputTests(ExtenderTests):
    @pytest.fixture(params=[1, 2], ids=["1_system", "2_systems"])
    def n_systems(self, request: pytest.FixtureRequest) -> int:
        """Number of systems to use in the tests.

        :param request: the pytest request.
        :return: the number of systems
        """
        return request.param

    @pytest.fixture(params=[torch.float32, torch.float64])
    def dtype(self, request: pytest.FixtureRequest) -> torch.dtype:
        """Data type in which to run the tests.

        :param request: the pytest request.
        :return: the dtype
        """
        return request.param

    @pytest.fixture(params=["cpu", "cuda"])
    def device(self, request: pytest.FixtureRequest) -> str:
        """Device in which to run the tests.

        :param request: the pytest request.
        :return: the device
        """
        if not torch.cuda.is_available() and request.param == "cuda":
            pytest.skip("CUDA is not available")
        return request.param

    def test_empty(
        self, hypers: dict, dataset_info: DatasetInfo, dtype: torch.dtype, device: str
    ) -> None:
        """Test that the extender returns an empty dictionary
        when no outputs are requested.

        :param hypers: A dictionary with the extender's hyper-parameters.
        :param dataset_info: Information containing details about the dataset, such as
            target quantities and atomic types.
        :param dtype: dtype in which to run the tests.
        :param device: device in which to run the tests.
        """
        extender = self.extender_cls(hypers, dataset_info)

        # We call the forward method of the extender with empty inputs
        # and outputs, and a dummy system.
        outputs: dict = {}
        inputs: dict = {}
        system = System(
            positions=torch.zeros((1, 3)),
            types=torch.tensor([1]),
            cell=torch.eye(3),
            pbc=torch.tensor([True, True, True]),
        )

        # Move everything to the requested dtype and device.
        system = system.to(dtype=dtype, device=device)
        extender = extender.to(dtype=dtype, device=device)

        result = extender(
            systems=[system], outputs=outputs, inputs=inputs, selected_atoms=None
        )

        # Check that the result is an empty dictionary
        assert result == {}

    def check_output(
        self,
        dataset_info: DatasetInfo,
        n_systems: int,
        extra_data: dict,
        targets: dict,
        dtype: torch.dtype,
        device: str,
    ) -> tuple[dict[str, TensorMap], dict[str, TensorMap]]:
        """Checks that the extender returns the correct output.

        Returns the inputs and outputs of the extender for further checks.

        :param dataset_info: Information containing details about the dataset,
            such as target quantities and atomic types.
        :param n_systems: number of systems to use in the test.
        :param extra_data: A dictionary containing the target names that
            are present in the dataset's extra_data.
        :param targets: A dictionary containing the target names that are
            present in the dataset's targets.
        :param dtype: dtype in which to run the tests.
        :param device: device in which to run the tests.

        :return: A tuple containing the dict of tensormaps passed as inputs
            to the extender and the dict of tensormaps returned as outputs
            by the extender.
        """

        input = extra_data
        output = targets

        hypers, expected_inputs, expected_outputs = self.build_hypers(
            input=input, output=output
        )

        extender = self.extender_cls(hypers, dataset_info)

        # We call the forward method with random values
        systems, inputs = self.get_random(
            dataset_info, expected_inputs, n_systems=n_systems
        )

        systems = [
            get_system_with_neighbor_lists(
                system, get_requested_neighbor_lists(extender)
            )
            for system in systems
        ]

        # Move everything to the requested dtype and device.
        systems = [system.to(dtype=dtype, device=device) for system in systems]
        inputs = {k: v.to(dtype=dtype, device=device) for k, v in inputs.items()}
        extender = extender.to(dtype=dtype, device=device)

        out_targets = {
            out_name: dataset_info.targets[out_name] for out_name in expected_outputs
        }

        result = extender(
            systems=systems,
            outputs={
                k: v.to_model_output() for k, v in extender.supported_outputs().items()
            },
            inputs=inputs,
            selected_atoms=None,
        )

        # Check that the result contains all requested outputs
        assert set(result.keys()) == set(expected_outputs)
        # Check that each output has the expected metadata
        for out_name in expected_outputs:
            out_tmap = result[out_name]
            layout = out_targets[out_name].layout.to(dtype=dtype, device=device)

            assert out_tmap.keys == layout.keys, (
                f"Output {out_name} has keys {out_tmap.keys}, "
                f"but expected {layout.keys}"
            )

            sample_kind = out_targets[out_name].sample_kind

            for key, layout_block in layout.items():
                out_block = out_tmap[key]
                assert out_block.samples.names == layout_block.samples.names

                if sample_kind == "system":
                    expected_samples = Labels.range("system", n_systems).to(
                        device=device
                    )
                else:
                    expected_samples = get_atom_samples(systems)

                assert out_block.samples == expected_samples, (
                    f"Output {out_name} block {key} has samples "
                    f"{out_block.samples}, "
                    f"but expected {expected_samples}"
                )

                assert out_block.components == layout_block.components, (
                    f"Output {out_name} block {key} has components "
                    f"{out_block.components}, "
                    f"but expected {layout_block.components}"
                )

                assert out_block.properties == layout_block.properties, (
                    f"Output {out_name} block {key} has properties "
                    f"{out_block.properties}, "
                    f"but expected {layout_block.properties}"
                )

        return inputs, result

    def test_output(
        self,
        dataset_info: DatasetInfo,
        n_systems: int,
        extra_data: dict,
        targets: dict,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        """Test that the extender returns the correct output.

        :param dataset_info: Information containing details about the dataset,
            such as target quantities and atomic types.
        :param n_systems: number of systems to use in the test.
        :param extra_data: A dictionary containing the target names that
            are present in the dataset's extra_data.
        :param targets: A dictionary containing the target names that are
            present in the dataset's targets.
        :param dtype: dtype in which to run the tests.
        :param device: device in which to run the tests.
        """

        self.check_output(
            dataset_info=dataset_info,
            n_systems=n_systems,
            extra_data=extra_data,
            targets=targets,
            dtype=dtype,
            device=device,
        )

    def test_unsupported_output(self, hypers: dict, dataset_info: DatasetInfo) -> None:
        """Test that the extender raises an error when requested
        outputs are not supported.

        :param hypers: A dictionary with the extender's hyper-parameters.
        :param dataset_info: Information containing details about the dataset, such as
            target quantities and atomic types.
        """
        extender = self.extender_cls(hypers, dataset_info)

        # We call the forward method of the extender with unsupported outputs
        # and a dummy system.
        outputs = {"unsupported_output": ModelOutput(sample_kind="system")}
        assert "unsupported_output" not in extender.supported_outputs()
        inputs: dict[str, TensorMap] = {}
        system = System(
            positions=torch.zeros((1, 3)),
            types=torch.tensor([1]),
            cell=torch.eye(3),
            pbc=torch.tensor([True, True, True]),
        )

        with pytest.raises(ValueError):
            extender(
                systems=[system], outputs=outputs, inputs=inputs, selected_atoms=None
            )
