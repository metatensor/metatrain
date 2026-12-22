from typing import Any, Optional

import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System

from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.data.target_info import get_generic_target_info
from metatrain.utils.extenders.helpers import UnavailableOutputError
from metatrain.utils.sum_over_atoms import sum_over_atoms

from ..abc import ExtenderInterface
from .documentation import Hypers


class GlobalMultipole(ExtenderInterface[Hypers]):
    """
    Computes a global multipole from local predictions.

    :param hypers: A dictionary with the extender's hyper-parameters.
    :param dataset_info: Information containing details about the dataset, such as
        target quantities and atomic types.
    """

    __checkpoint_version__ = 1

    def __init__(self, hypers: Hypers, dataset_info: DatasetInfo):
        super().__init__(hypers, dataset_info)

        self.hypers = hypers

        # Origin the positions are referred to. Stored as a plain string so
        # that the forward stays TorchScript-friendly.
        origin = hypers["origin"]
        if origin not in ("center_of_charge", "absolute"):
            raise ValueError(
                f"Invalid 'origin' for the global multipoles extender: {origin!r}. "
                f"Expected either 'center_of_charge' or 'absolute'."
            )
        self.origin: str = origin

        # Get the information about the output targets from the dataset info
        out_names = hypers["outputs"]
        if isinstance(out_names, str):
            out_names = [out_names]
        if out_names is None:
            raise ValueError(
                "GlobalMultipole extender requires at least one output target"
            )
        for k in out_names:
            if k not in dataset_info.targets:
                raise UnavailableOutputError(
                    f"GlobalMultipole extender requested output {k} but it is not "
                    f"present in the dataset info"
                )
        self.out_targets = {k: dataset_info.targets[k] for k in out_names}

        # Get the information for the input targets.
        input_names = hypers["inputs"]
        if isinstance(input_names, str):
            input_names = [input_names]
        elif input_names is None:
            input_names = [
                f"mtt::extender_aux::global_multipoles::{out_name.replace('mtt::', '')}"
                for out_name in out_names
            ]

        if len(input_names) != len(out_names):
            raise ValueError(
                f"Global multipoles extender expects the same number of input "
                f"and output targets, but got {len(input_names)} inputs and "
                f"{len(out_names)} outputs"
            )

        # Build the target infos that the extender will request.
        self._input_target_infos = {}
        for in_name, (out_name, out_target) in zip(
            input_names, self.out_targets.items(), strict=True
        ):
            if out_target.sample_kind != "system":
                raise ValueError(
                    f"Global multipoles extender only supports system-level outputs, "
                    f"but {out_name} has sample kind "
                    f"{out_target.sample_kind}"
                )
            if not out_target.is_spherical:
                raise ValueError(
                    f"Global multipoles extender only supports spherical outputs, "
                    f"but {out_name} has components "
                    f"{out_target.layout.components}"
                )
            if torch.any(out_target.layout.keys["o3_sigma"] != 1):
                raise ValueError(
                    "Global multipoles extender only supports o3_sigma=1 outputs."
                )

            max_degree = out_target.layout.keys["o3_lambda"].max().item()
            if max_degree > 1:
                raise ValueError(
                    f"Global multipoles extender only supports multipoles up "
                    f"to l=1 for now, but {out_name} has max degree "
                    f"{max_degree}"
                )

            n_properties = [
                len(block.properties) for block in out_target.layout.blocks()
            ]
            if len(set(n_properties)) > 1:
                raise ValueError(
                    f"Global multipoles extender only supports outputs with the same "
                    f"number of properties for all blocks, but {out_name} has "
                    f"different numbers of properties: {n_properties}"
                )

            out_target.layout.set_info("max_degree", str(max_degree))
            out_target.layout.set_info("input_name", in_name)

            # Get the input that we will request from the model, which are
            # the local multipoles up to the degree of the output multipole.
            input_target_info = get_generic_target_info(
                in_name,
                {
                    "quantity": "",
                    "unit": "",
                    "type": {
                        "spherical": {
                            "irreps": [
                                {"o3_lambda": i, "o3_sigma": 1}
                                for i in range(max_degree + 1)
                            ]
                        }
                    },
                    "num_subtargets": n_properties[0],
                    "sample_kind": "atom",
                },
            )

            # If the input is in the dataset, check if it is compatible with the
            # input that we expect. If so, use it.
            if in_name in dataset_info.targets or in_name in dataset_info.extra_data:
                # The input is present in the dataset info, check if the
                # target that we built is compatible with the one in the
                # dataset info. If it is, use it as our input
                target_info = (
                    dataset_info.targets.get(in_name)
                    or dataset_info.extra_data[in_name]
                )

                try:
                    _check_compatible_target_infos(target_info, input_target_info)
                except AssertionError:
                    raise ValueError(
                        f"GlobalMultipole extender requested input {in_name} but we"
                        f" found '{in_name}' in the dataset and it is not compatible "
                        f" as an input for the extender. "
                    )

                self._input_target_infos[in_name] = target_info
            else:
                self._input_target_infos[in_name] = input_target_info

    def requested_extender_inputs(
        self, outputs: Optional[dict[str, ModelOutput]] = None
    ) -> dict[str, TargetInfo]:
        """
        Returns the inputs that the extender requires to produce some outputs.

        :param outputs: Dictionary of the outputs that will be
            requested to the extender. If ``None``, the extender
            should return the inputs that it needs to produce all
            the outputs.
        :return: A dictionary with all the required inputs.
        """
        if outputs is None:
            return self._input_target_infos

        requested_inputs: dict[str, TargetInfo] = {}
        for out_name, (in_name, target_info) in zip(
            self.out_targets, self._input_target_infos.items(), strict=True
        ):
            if out_name in outputs:
                requested_inputs[in_name] = target_info

        return requested_inputs

    def supported_outputs(self) -> dict[str, TargetInfo]:
        """
        Returns the supported outputs for the extender.

        :return: A dictionary with the target infos of the supported outputs.
        """
        return self.out_targets

    def forward(
        self,
        systems: list[System],
        outputs: dict[str, ModelOutput],
        inputs: dict[str, TensorMap],
        selected_atoms: Optional[Labels] = None,
    ) -> dict[str, TensorMap]:
        if len(outputs) == 0:
            # Quick exit if no output of this extender is requested
            return {}

        for out_name in outputs:
            if out_name not in self.out_targets:
                raise ValueError(
                    f"Global multipoles extender does not support output {out_name}. "
                    f"Supported outputs are: {list(self.supported_outputs().keys())}"
                )

        device = systems[0].positions.device

        positions = torch.cat([system.positions for system in systems], dim=0)

        if self.origin == "center_of_charge":
            # Enforce origin independence by referring the positions of each
            # system to its own centre of nuclear charge. The per-system sums
            # are done with a scatter over the concatenated batch; note that
            # the origin is computed per system and never over the whole batch,
            # which would make the prediction depend on how systems are
            # batched together.
            nuclear_charges = torch.cat([system.types for system in systems], dim=0).to(
                positions.dtype
            )
            sizes = torch.tensor(
                [len(system) for system in systems], device=device, dtype=torch.long
            )
            system_indices = torch.repeat_interleave(
                torch.arange(len(systems), device=device), sizes
            )
            totals = torch.zeros(
                len(systems), dtype=positions.dtype, device=device
            ).index_add_(0, system_indices, nuclear_charges)
            origins = torch.zeros(
                (len(systems), 3), dtype=positions.dtype, device=device
            ).index_add_(0, system_indices, nuclear_charges.unsqueeze(1) * positions)
            origins = origins / totals.unsqueeze(1)

            positions = positions - origins[system_indices]

        # Reorder the axes to match the spherical harmonics convention
        # (x, y, z) -> (y, z, x)
        positions = positions[:, [1, 2, 0]]
        if selected_atoms is not None:
            # Here we should filter out the positions only for the selected atoms
            raise NotImplementedError(
                "Global multipoles extender does not support selected atoms yet."
            )

        return_dict: dict[str, TensorMap] = {}
        for out_name in outputs:
            out_target = self.out_targets[out_name]

            layout = out_target.layout.to(device)
            info = layout.info()
            max_degree = int(info["max_degree"])

            # Get the local predictions for each degree in the multipole expansion
            input_tmap = inputs[info["input_name"]]
            local_values = [
                input_tmap.block(dict(o3_lambda=ell, o3_sigma=1)).values
                for ell in range(max_degree + 1)
            ]

            # Compute the local contributions to the global multipole for each degree
            local_contribs = []
            for ell in range(max_degree + 1):
                if ell == 0:
                    local_contribs.append(local_values[ell])
                elif ell == 1:
                    local_contribs.append(
                        torch.einsum(
                            "sp, sx -> sxp",
                            local_contribs[ell - 1].squeeze(1),
                            positions,
                        )
                        + local_values[ell]
                    )

            # Build a tensor map with the requested multipole degrees.
            local_tmap = TensorMap(
                keys=layout.keys,
                blocks=[
                    TensorBlock(
                        values=local_contribs[key["o3_lambda"]],
                        samples=input_tmap.block(0).samples,
                        components=layout_block.components,
                        properties=layout_block.properties,
                    )
                    for key, layout_block in layout.items()
                ],
            )

            return_dict[out_name] = sum_over_atoms(local_tmap)

        return return_dict

    def get_checkpoint(self, best_state_dict: Optional[dict[str, Any]] = None) -> dict:
        state_dict = self.state_dict()
        return {
            "extender_name": "global_multipoles",
            "extender_ckpt_version": self.__checkpoint_version__,
            "extender_data": {
                "hypers": self.hypers,
                "dataset_info": self.dataset_info,
            },
            "model_state_dict": state_dict,
        }

    @classmethod
    def load_checkpoint(
        cls, checkpoint: dict[str, Any], context: str
    ) -> "GlobalMultipole":
        if checkpoint["extender_ckpt_version"] != cls.__checkpoint_version__:
            raise ValueError(
                f"Invalid checkpoint version for the extender: "
                f"expected {cls.__checkpoint_version__}, got "
                f"{checkpoint['extender_ckpt_version']}"
            )

        extender = cls(
            hypers=checkpoint["extender_data"]["hypers"],
            dataset_info=checkpoint["extender_data"]["dataset_info"],
        )

        extender.load_state_dict(checkpoint["model_state_dict"])
        return extender

    def remove_output(self, target_name: str) -> None:
        """
        Remove the specified output from the extender.

        :param target_name: Name of the output to remove.
        """
        if target_name not in self.out_targets:
            raise ValueError(
                f"Cannot remove output {target_name} because it is not supported "
                f"by this extender. Supported outputs are: "
                f"{list(self.supported_outputs().keys())}"
            )

        in_name = self.out_targets[target_name].layout.info()["input_name"]
        del self.out_targets[target_name]

        # Remove the input, unless another output also uses it
        still_used = [t.layout.info()["input_name"] for t in self.out_targets.values()]
        if in_name not in still_used:
            del self._input_target_infos[in_name]

        # Update the hypers to remove the output
        outputs = self.hypers["outputs"]
        assert outputs is not None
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


def _check_compatible_target_infos(
    target_info1: TargetInfo, target_info2: TargetInfo
) -> None:
    """Check that two target infos have compatible layouts.

    :param target_info1: The first target info.
    :param target_info2: The second target info.
    :raises ValueError: If the layouts are not compatible.
    """

    assert target_info1.sample_kind == target_info2.sample_kind
    assert target_info1.is_spherical == target_info2.is_spherical

    layout1 = target_info1.layout
    layout2 = target_info2.layout

    for (key1, block1), (key2, block2) in zip(
        layout1.items(), layout2.items(), strict=True
    ):
        assert key1 == key2

        assert block1.samples.values.shape == block2.samples.values.shape, (
            f"Sample shapes do not match for key {key1}: "
            f"{block1.samples.values.shape} vs {block2.samples.values.shape}"
        )
        assert block1.components == block2.components

        assert block1.properties == block2.properties
