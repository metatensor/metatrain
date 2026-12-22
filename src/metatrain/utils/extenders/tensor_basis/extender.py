from typing import Any, Dict, List, Optional

import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, NeighborListOptions, System

from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.data.target_info import get_generic_target_info
from metatrain.utils.extenders.helpers import UnavailableOutputError
from metatrain.utils.sum_over_atoms import sum_over_atoms

from ..abc import ExtenderInterface
from .basis import ClebschGordanReal, SphericalTensorBasis
from .documentation import Hypers


def concatenate_structures(
    systems: list[System], requested_nl: NeighborListOptions
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """
    Concatenate a list of systems into a single batch.

    :param systems: List of systems to concatenate.
    :param requested_nl: The neighbor list that was requested by the tensor basis.
    :return: A tuple containing the concatenated positions, centers, neighbors,
        species, cells, and cell shifts.
    """
    positions = []
    centers = []
    neighbors = []
    species = []
    cell_shifts = []
    cells = []
    node_counter = 0

    for system in systems:
        positions.append(system.positions)
        species.append(system.types)

        neighbor_list = system.get_neighbor_list(requested_nl)
        nl_values = neighbor_list.samples.values

        centers.append(nl_values[:, 0] + node_counter)
        neighbors.append(nl_values[:, 1] + node_counter)
        cell_shifts.append(nl_values[:, 2:])

        cells.append(system.cell)

        node_counter += len(system.positions)

    positions = torch.cat(positions)
    centers = torch.cat(centers)
    neighbors = torch.cat(neighbors)
    species = torch.cat(species)
    cells = torch.stack(cells)
    cell_shifts = torch.cat(cell_shifts)

    return (
        positions,
        centers,
        neighbors,
        species,
        cells,
        cell_shifts,
    )


class TensorBasis(ExtenderInterface[Hypers]):
    """
    Provides a tensor basis in which to predict spherical and Cartesian tensor
    targets.

    :param hypers: A dictionary with the extender's hyper-parameters.
    :param dataset_info: Information containing details about the dataset, such as
        target quantities and atomic types.
    """

    __checkpoint_version__ = 2

    _cartesian_rank: Dict[str, int]

    def __init__(self, hypers: Hypers, dataset_info: DatasetInfo):
        super().__init__(hypers, dataset_info)

        self.requested_nl = NeighborListOptions(
            cutoff=self.hypers["soap"]["cutoff"]["radius"],
            full_list=True,
            strict=True,
            requestor="TensorBasis",
        )

        # Helper to map from atomic number to the index of that atomic
        # number in the list of atomic types.
        species_to_species_index = torch.empty(
            max(dataset_info.atomic_types) + 1, dtype=torch.long
        )
        species_to_species_index[torch.tensor(dataset_info.atomic_types)] = (
            torch.arange(len(dataset_info.atomic_types))
        )
        self.register_buffer(
            "species_to_species_index", species_to_species_index, persistent=False
        )

        # Get the information about the output targets from the dataset info
        outputs = hypers["outputs"]
        if isinstance(outputs, str):
            outputs = [outputs]
        if outputs is None:
            raise ValueError("TensorBasis extender requires at least one output target")
        for k in outputs:
            if k not in dataset_info.targets:
                raise UnavailableOutputError(
                    f"TensorBasis extender requested output {k} but it is not "
                    f"present in the dataset info"
                )
        self.out_targets = {name: dataset_info.targets[name] for name in outputs}

        # Names for the inputs that we will request from the model
        inputs = hypers["inputs"]
        if isinstance(inputs, str):
            inputs = [inputs]
        if inputs is None:
            inputs = [
                f"mtt::extender_aux::tensor_basis::{name.replace('mtt::', '')}"
                for name in outputs
            ]
        if len(inputs) != len(outputs):
            raise ValueError(
                "TensorBasis extender requires the same number of "
                "input and output targets"
            )
        self._input_names = inputs

        self._out_to_input_name = {
            out_name: in_name
            for out_name, in_name in zip(
                self.out_targets, self._input_names, strict=True
            )
        }

        # Build the basis calculators for each target,
        # and the output that we have to request from the model
        soap_hypers = hypers["soap"]
        add_lambda_basis = hypers["add_lambda_basis"]
        self.basis_calculators = torch.nn.ModuleDict({})
        self._input_target_infos = {}
        self._cartesian_rank = {}
        self._num_properties: Dict[str, List[int]] = {}
        for input_name, target_name in zip(
            self._input_names, self.out_targets, strict=True
        ):
            target = self.out_targets[target_name]
            # Cartesian targets are predicted as their spherical components and
            # converted back in the forward pass.
            if target.is_spherical:
                irreps = [
                    (int(key["o3_lambda"]), int(key["o3_sigma"]))
                    for key in target.layout.keys
                ]
                num_properties = [len(b.properties) for b in target.layout.blocks()]
            elif target.is_cartesian:
                rank = len(target.layout.block().components)
                if rank == 1:
                    irreps = [(1, 1)]
                elif rank == 2:
                    irreps = [(0, 1), (1, -1), (2, 1)]
                else:
                    raise ValueError(
                        "TensorBasis extender does not support Cartesian tensors "
                        f"with rank > 2, but '{target_name}' has rank {rank}."
                    )
                self._cartesian_rank[target_name] = rank
                num_properties = [len(target.layout.block().properties)] * len(irreps)
            else:
                raise ValueError(
                    "TensorBasis extender only supports spherical and Cartesian "
                    f"targets, but '{target_name}' is neither."
                )
            self._num_properties[target_name] = num_properties

            # Get one basis calculator for each irrep of the target.
            self.basis_calculators[target_name] = torch.nn.ModuleList(
                [
                    SphericalTensorBasis(
                        dataset_info.atomic_types,
                        soap_hypers,
                        o3_lambda=o3_lambda,
                        o3_sigma=o3_sigma,
                        add_lambda_basis=add_lambda_basis,
                    )
                    for o3_lambda, o3_sigma in irreps
                ]
            )

            # Build the input that we will request from the model.
            # We will ask for invariant coefficients. For each block we ask for
            # 2l+1 coefficients for each property (twice as many with the lambda
            # basis), since the basis will have that many tensors.
            # We ask for all the coefficients in a single block, we will untangle
            # them in the forward pass.
            num_coefficients = sum(
                (2 * o3_lambda + 1)
                * n_properties
                * (2 if module.add_lambda_basis else 1)
                for (o3_lambda, _), n_properties, module in zip(
                    irreps,
                    num_properties,
                    self.basis_calculators[target_name],
                    strict=True,
                )
            )
            input_target_info = get_generic_target_info(
                "tensor_basis_coefficients",
                {
                    "quantity": "_",
                    "unit": "",
                    "type": "scalar",
                    "num_subtargets": num_coefficients,
                    "sample_kind": "atom",
                },
            )

            # If the input is in the dataset, check if it is compatible with the
            # input that we expect. If so, use it.
            if (
                input_name in dataset_info.targets
                or input_name in dataset_info.extra_data
            ):
                # The input is present in the dataset info, check if
                # the target that we built is compatible with the one
                # in the dataset info. If it is, use it as our input
                target_info = (
                    dataset_info.targets.get(input_name)
                    or dataset_info.extra_data[input_name]
                )

                try:
                    _check_compatible_target_infos(target_info, input_target_info)
                except AssertionError:
                    raise ValueError(
                        f"TensorBasis extender requested input {input_name} but"
                        f" we found '{input_name}' in the dataset and it is not"
                        f" compatible as an input for the extender. "
                    )

                self._input_target_infos[input_name] = target_info
            else:
                self._input_target_infos[input_name] = input_target_info

        # Spherical (l=0,1,2) to rank-2 Cartesian conversion matrix W[i,j,M], with
        # the convention m=-1→y, m=0→z, m=1→x.
        U = torch.tensor(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64
        )
        cg = ClebschGordanReal()
        sph_to_cart_rank2 = torch.cat(
            [
                torch.einsum("im,jn,mnp->ijp", U, U, cg.get((1, 1, L)).to(U.dtype))
                for L in [0, 1, 2]
            ],
            dim=2,
        )
        self.register_buffer("sph_to_cart_rank2", sph_to_cart_rank2, persistent=False)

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
        for out_name in outputs:
            if out_name in self._out_to_input_name:
                input_name = self._out_to_input_name[out_name]
                target_info = self._input_target_infos[input_name]
                requested_inputs[input_name] = target_info

        return requested_inputs

    def requested_neighbor_lists(
        self,
    ) -> List[NeighborListOptions]:
        return [self.requested_nl]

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
        if selected_atoms is not None:
            raise ValueError("TensorBasis extender does not support selected_atoms. ")

        if len(outputs) == 0:
            # Quick exit if no output of this extender is requested
            return {}

        for out_name in outputs:
            if out_name not in self.out_targets:
                raise ValueError(
                    f"TensorBasis extender does not support output {out_name}. "
                    f"Supported outputs are: {list(self.supported_outputs().keys())}"
                )

        device = systems[0].positions.device

        # -------------------------------
        #   Get structure information
        # -------------------------------

        system_sizes = [len(system) for system in systems]
        system_sizes_tensor = torch.tensor(system_sizes, device=device)
        system_indices = torch.repeat_interleave(
            torch.arange(len(systems), device=device), system_sizes_tensor
        )
        atom_indices = torch.cat(
            [torch.arange(size, device=device) for size in system_sizes]
        )
        sample_values = torch.stack([system_indices, atom_indices], dim=1)

        (
            positions,
            centers,
            neighbors,
            species,
            cells,
            cell_shifts,
        ) = concatenate_structures(systems, self.requested_nl)
        species = self.species_to_species_index[species]

        # somehow the backward of this operation is very slow at evaluation,
        # where there is only one cell, therefore we simplify the calculation
        # for that case
        if len(cells) == 1:
            cell_contributions = cell_shifts.to(cells.dtype) @ cells[0]
        else:
            cell_contributions = torch.einsum(
                "ab, abc -> ac",
                cell_shifts.to(cells.dtype),
                cells[system_indices][centers],
            )

        interatomic_vectors = (
            positions[neighbors] - positions[centers] + cell_contributions
        )

        # ------------------------------------
        #   Build the values for each target
        # ------------------------------------

        samples = Labels(names=["system", "atom"], values=sample_values)
        return_dict: dict[str, TensorMap] = {}
        for target_name, basis_calculators in self.basis_calculators.items():
            if target_name in outputs:
                target_info = self.out_targets[target_name].to(device)
                input_name = self._out_to_input_name[target_name]
                target_invariant_coefficients = inputs[input_name].block().values
                num_properties = self._num_properties[target_name]

                offset = 0
                values: list[torch.Tensor] = []
                for i, basis_calculator in enumerate(basis_calculators):
                    tensor_basis = basis_calculator(
                        interatomic_vectors, centers, neighbors, species
                    )

                    # Get the invariant coefficients for this block
                    n_properties = num_properties[i]
                    n_basis = tensor_basis.shape[2]
                    count = n_properties * n_basis
                    invariant_coefficients = target_invariant_coefficients[
                        :, offset : offset + count
                    ].reshape(-1, n_properties, n_basis)
                    offset += count

                    # Multiply the invariant coefficients by the tensor basis
                    # to get the final values for each atom.
                    values.append(
                        torch.einsum(
                            "spb, scb -> scp", invariant_coefficients, tensor_basis
                        )
                    )

                if target_name in self._cartesian_rank:
                    if self._cartesian_rank[target_name] == 1:
                        # (y, z, x) -> (x, y, z)
                        cartesian = values[0].roll(1, 1)
                    else:
                        # [atom, 1+3+5, property] -> [atom, 3, 3, property]
                        cartesian = torch.einsum(
                            "ijM,nMp->nijp",
                            self.sph_to_cart_rank2,
                            torch.cat(values, dim=1),
                        )
                        if target_name.split("/")[0] == "non_conservative_stress":
                            cartesian = _process_non_conservative_stress(
                                cartesian, systems, system_indices
                            )
                    layout_block = target_info.layout.block()
                    blocks = [
                        TensorBlock(
                            values=cartesian,
                            samples=samples,
                            components=layout_block.components,
                            properties=layout_block.properties,
                        )
                    ]
                else:
                    blocks = [
                        TensorBlock(
                            values=values[i],
                            samples=samples,
                            components=layout_block.components,
                            properties=layout_block.properties,
                        )
                        for i, layout_block in enumerate(target_info.layout.blocks())
                    ]

                tmap = TensorMap(keys=target_info.layout.keys, blocks=blocks)

                if target_info.sample_kind == "system":
                    tmap = sum_over_atoms(tmap)
                return_dict[target_name] = tmap

        return return_dict

    def get_checkpoint(self, best_state_dict: Optional[dict[str, Any]] = None) -> dict:
        state_dict = self.state_dict()
        return {
            "extender_name": "tensor_basis",
            "extender_ckpt_version": self.__checkpoint_version__,
            "extender_data": {
                "hypers": self.hypers,
                "dataset_info": self.dataset_info,
            },
            "model_state_dict": state_dict,
            "best_model_state_dict": best_state_dict or state_dict,
        }

    @classmethod
    def load_checkpoint(cls, checkpoint: dict[str, Any], context: str) -> "TensorBasis":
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

        model_state_dict = checkpoint["model_state_dict"]
        if context in ["finetune", "export"]:
            # Load the best model state dict if available
            model_state_dict = checkpoint.get("best_model_state_dict", model_state_dict)

        # Move the extender to the dtype of the checkpoint before loading the state
        # dict, otherwise the weights would be cast to the default dtype
        dtype = next(
            value.dtype
            for value in model_state_dict.values()
            if isinstance(value, torch.Tensor) and value.is_floating_point()
        )
        extender.to(dtype).load_state_dict(model_state_dict)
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

        in_name = self._out_to_input_name.pop(target_name)
        del self.out_targets[target_name]
        del self.basis_calculators[target_name]
        del self._num_properties[target_name]
        self._cartesian_rank.pop(target_name, None)

        # Remove the input, unless another output also uses it
        if in_name not in self._out_to_input_name.values():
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

        assert len(block1.properties) == len(block2.properties)


def _process_non_conservative_stress(
    values: torch.Tensor,
    systems: list[System],
    system_indices: torch.Tensor,
) -> torch.Tensor:
    """
    Symmetrize and normalize by cell volume a rank-2 Cartesian tensor
    representing non-conservative stress.

    :param values: Per-atom values, shape ``[n_atoms, 3, 3, n_props]``.
    :param systems: List of systems (to extract cell volumes).
    :param system_indices: Tensor mapping each atom to its system index ``[n_atoms]``.
    :return: Processed values with the same shape.
    """
    volumes = torch.stack([torch.abs(torch.det(system.cell)) for system in systems])
    # Zero volume → inf (non-periodic directions have zero cell vectors)
    volumes[volumes == 0.0] = torch.inf
    values = values / volumes[system_indices].reshape(-1, 1, 1, 1)
    return (values + values.transpose(1, 2)) / 2.0
