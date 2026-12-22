from typing import Any, Optional

import metatensor.torch as mts
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System

from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.units import units_are_equivalent

from ..abc import ExtenderInterface
from ..helpers import UnavailableOutputError
from .documentation import Hypers


def _resolve_input_names(
    inputs: str | list[str] | None, outputs: list[str]
) -> list[str]:
    """Resolve one input name per output, preserving the configured order.

    :param inputs: Explicit input names, or None to derive them from the outputs.
    :param outputs: The normalized list of output names.
    :return: Input names in the same order as their corresponding outputs.
    """
    if inputs is None:
        return [
            f"mtt::extender_aux::mean_pooling::{output.removeprefix('mtt::')}"
            for output in outputs
        ]
    if isinstance(inputs, str):
        inputs = [inputs]
    if len(inputs) != len(outputs):
        raise ValueError(
            "mean_pooling extender expects the same number of input and output "
            f"targets, but got {len(inputs)} inputs and {len(outputs)} outputs"
        )
    return inputs


class MeanPooling(ExtenderInterface[Hypers]):
    """Average atomic scalar values within each system.

    :param hypers: Extender options specifying the input and output names.
    :param dataset_info: The target metadata for the training data.
    """

    __checkpoint_version__ = 1

    def __init__(self, hypers: Hypers, dataset_info: DatasetInfo):
        super().__init__(hypers, dataset_info)

        output_names = hypers["outputs"]
        if isinstance(output_names, str):
            output_names = [output_names]
        if not output_names or len(set(output_names)) != len(output_names):
            raise ValueError("mean_pooling requires one or more distinct outputs")

        input_names = _resolve_input_names(hypers.get("inputs"), output_names)

        self.input_by_output: dict[str, str] = {}
        self.input_infos: dict[str, TargetInfo] = {}
        self.output_infos: dict[str, TargetInfo] = {}
        self.output_properties: dict[str, Labels] = {}
        for input_name, output_name in zip(input_names, output_names, strict=True):
            target, atomic_input = self._get_pair_metadata(
                dataset_info, input_name, output_name
            )
            existing_input = self.input_infos.get(input_name)
            if existing_input is not None and not self._valid_scalar_input(
                existing_input, atomic_input
            ):
                raise ValueError(
                    f"Conflicting requirements for mean_pooling input '{input_name}'"
                )
            self.input_by_output[output_name] = input_name
            self.input_infos.setdefault(input_name, atomic_input)
            self.output_infos[output_name] = target
            self.output_properties[output_name] = target.layout.block().properties

    @staticmethod
    def _get_pair_metadata(
        dataset_info: DatasetInfo, input_name: str, output_name: str
    ) -> tuple[TargetInfo, TargetInfo]:
        if output_name not in dataset_info.targets:
            raise UnavailableOutputError(f"Missing mean_pooling target {output_name}")
        target = dataset_info.targets[output_name]
        if (
            not target.is_scalar
            or target.sample_kind != "system"
            or len(target.layout.block().properties) != 1
        ):
            raise ValueError(
                "mean_pooling requires a single scalar property per system"
            )
        block = target.layout.block()
        atomic_block = TensorBlock(
            values=block.values,
            samples=Labels(["system", "atom"], block.samples.values.reshape(0, 2)),
            components=[],
            properties=block.properties,
        )
        layout = TensorMap(target.layout.keys, [atomic_block])
        required_input = TargetInfo(layout, quantity=target.quantity, unit=target.unit)
        atomic_input = dataset_info.targets.get(input_name)
        if atomic_input is None:
            atomic_input = dataset_info.extra_data.get(input_name)
        if atomic_input is None:
            atomic_input = required_input
        elif atomic_input.sample_kind != "atom":
            raise ValueError(
                f"mean_pooling only supports atom-to-system pooling. "
                f"Input '{input_name}' has unsupported sample kind "
                f"'{atomic_input.sample_kind}'."
            )
        elif not MeanPooling._valid_scalar_input(atomic_input, required_input):
            raise ValueError(f"Incompatible layout for atomic input {input_name}")
        return target, atomic_input

    @staticmethod
    def _valid_scalar_input(produced: TargetInfo, requested: TargetInfo) -> bool:
        return (
            produced.is_scalar
            and len(produced.layout.block().properties) == 1
            and produced.quantity == requested.quantity
            and units_are_equivalent(produced.unit, requested.unit)
            and mts.equal_metadata(
                produced.layout,
                requested.layout,
                check=["samples", "components"],
                check_gradients=False,
            )
        )

    def supported_outputs(self) -> dict[str, TargetInfo]:
        return self.output_infos

    def requested_extender_inputs(
        self, outputs: Optional[dict[str, ModelOutput]] = None
    ) -> dict[str, TargetInfo]:
        if outputs is None:
            return self.input_infos

        requested: dict[str, TargetInfo] = {}
        for output_name, input_name in self.input_by_output.items():
            if output_name in outputs:
                requested[input_name] = self.input_infos[input_name]
        return requested

    def forward(
        self,
        systems: list[System],
        outputs: dict[str, ModelOutput],
        inputs: dict[str, TensorMap],
        selected_atoms: Optional[Labels] = None,
    ) -> dict[str, TensorMap]:
        for output_name in outputs:
            if output_name not in self.input_by_output:
                raise ValueError(
                    f"This extender does not support output '{output_name}'"
                )

        result: dict[str, TensorMap] = {}
        for output_name, input_name in self.input_by_output.items():
            if output_name not in outputs:
                continue
            request = outputs[output_name]
            if request.sample_kind != "system":
                raise ValueError("mean_pooling only produces system-level outputs")
            if request.explicit_gradients:
                raise ValueError("mean_pooling does not support explicit gradients")
            atomic_input = inputs[input_name]
            if atomic_input.sample_names != ["system", "atom"]:
                raise ValueError(
                    f"mean_pooling only supports atom-to-system pooling. "
                    f"Input '{input_name}' must have sample kind 'atom' "
                    f"with samples ['system', 'atom'], got {atomic_input.sample_names}."
                )
            if (
                len(atomic_input.keys) != 1
                or atomic_input.block().components
                or len(atomic_input.block().properties) != 1
            ):
                raise ValueError(
                    f"mean_pooling input '{input_name}' must have one scalar property"
                )
            if selected_atoms is not None:
                atomic_input = mts.slice(atomic_input, "samples", selected_atoms)
            pooled = mts.mean_over_samples(atomic_input, "atom")
            block = pooled.block()
            properties = self.output_properties[output_name].to(block.values.device)
            if block.properties != properties:
                output_block = TensorBlock(
                    block.values, block.samples, block.components, properties
                )
                for parameter in block.gradients_list():
                    gradient = block.gradient(parameter)
                    output_block.add_gradient(
                        parameter,
                        TensorBlock(
                            gradient.values,
                            gradient.samples,
                            gradient.components,
                            properties,
                        ),
                    )
                pooled = TensorMap(pooled.keys, [output_block])
            result[output_name] = pooled

        return result

    def get_checkpoint(self, best_state_dict: Optional[dict[str, Any]] = None) -> dict:
        return {
            "extender_name": "mean_pooling",
            "extender_ckpt_version": self.__checkpoint_version__,
            "extender_data": {"hypers": self.hypers, "dataset_info": self.dataset_info},
            "model_state_dict": self.state_dict(),
        }

    @classmethod
    def load_checkpoint(cls, checkpoint: dict[str, Any], context: str) -> "MeanPooling":
        if checkpoint["extender_ckpt_version"] != cls.__checkpoint_version__:
            raise ValueError("Unsupported mean_pooling checkpoint version")
        extender = cls(**checkpoint["extender_data"])
        extender.load_state_dict(checkpoint["model_state_dict"])
        return extender

    def remove_output(self, target_name: str) -> None:
        """
        Remove the specified output from the extender.

        :param target_name: Name of the output to remove.
        """
        if target_name not in self.output_infos:
            raise ValueError(
                f"Cannot remove output {target_name} because it is not supported "
                f"by this extender. Supported outputs are: "
                f"{list(self.supported_outputs().keys())}"
            )

        in_name = self.input_by_output.pop(target_name)
        del self.output_infos[target_name]
        del self.output_properties[target_name]

        # Remove the input, unless another output also uses it
        if in_name not in self.input_by_output.values():
            del self.input_infos[in_name]

        # Update the hypers to remove the output
        outputs = self.hypers["outputs"]
        if isinstance(outputs, str):
            outputs = [outputs]
        out_index = outputs.index(target_name)
        self.hypers["outputs"] = outputs[:out_index] + outputs[out_index + 1 :]
        # Also remove the corresponding input (if it is there)
        inputs = self.hypers["inputs"]
        if isinstance(inputs, str):
            inputs = [inputs]
        if inputs is not None:
            self.hypers["inputs"] = inputs[:out_index] + inputs[out_index + 1 :]
