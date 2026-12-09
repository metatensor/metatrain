import logging
from collections.abc import Mapping
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import metatensor.torch as mts
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatensor.torch.learn.nn import Linear as LinearMap
from metatensor.torch.learn.nn import ModuleMap
from metatomic.torch import (
    AtomisticModel,
    ModelCapabilities,
    ModelMetadata,
    ModelOutput,
    NeighborListOptions,
    System,
)

from metatrain.utils.abc import ModelInterface, common_upgrade_checkpoint
from metatrain.utils.architectures import get_default_hypers
from metatrain.utils.data import TargetInfo
from metatrain.utils.data.atom_pair_helpers import check_no_atom_pair_targets
from metatrain.utils.data.dataset import DatasetInfo
from metatrain.utils.data.target_info import get_features_info
from metatrain.utils.dtype import dtype_to_str
from metatrain.utils.hypers import raise_if_hypers_mismatch
from metatrain.utils.long_range import DummyLongRangeFeaturizer, LongRangeFeaturizer
from metatrain.utils.metadata import merge_metadata
from metatrain.utils.sum_over_atoms import sum_over_atoms

from . import checkpoints
from .documentation import ModelHypers
from .modules.power_spectrum import SoapPowerSpectrum


class Identity(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: TensorMap) -> TensorMap:
        return x


class MLPMap(ModuleMap):
    def __init__(self, atomic_types: List[int], hypers: dict) -> None:
        # hardcoded for now, but could be a hyperparameter
        activation_function = torch.nn.SiLU()

        # Build a neural network for each species
        nns_per_species = []
        for _ in atomic_types:
            module_list: List[torch.nn.Module] = []
            for _ in range(hypers["num_hidden_layers"]):
                if len(module_list) == 0:
                    module_list.append(
                        torch.nn.Linear(
                            hypers["input_size"],
                            hypers["num_neurons_per_layer"],
                            bias=False,
                        )
                    )
                else:
                    module_list.append(
                        torch.nn.Linear(
                            hypers["num_neurons_per_layer"],
                            hypers["num_neurons_per_layer"],
                            bias=False,
                        )
                    )
                module_list.append(activation_function)

            nns_per_species.append(torch.nn.Sequential(*module_list))
        in_keys = Labels(
            "center_type",
            values=torch.tensor(atomic_types).reshape(-1, 1),
        )
        out_properties = [
            Labels(
                names=["feature"],
                values=torch.arange(
                    hypers["num_neurons_per_layer"],
                ).reshape(-1, 1),
            )
            for _ in range(len(in_keys))
        ]
        super().__init__(in_keys, nns_per_species, out_properties)
        self.activation_function = activation_function


class LayerNormMap(ModuleMap):
    def __init__(self, atomic_types: List[int], n_layer: int) -> None:
        # one layernorm for each species
        layernorm_per_species = []
        for _ in atomic_types:
            layernorm_per_species.append(torch.nn.LayerNorm((n_layer,)))

        in_keys = Labels(
            "center_type",
            values=torch.tensor(atomic_types).reshape(-1, 1),
        )
        out_properties = [
            Labels(
                names=["feature"],
                values=torch.arange(n_layer).reshape(-1, 1),
            )
            for _ in range(len(in_keys))
        ]
        super().__init__(in_keys, layernorm_per_species, out_properties)


class MLPHeadMap(ModuleMap):
    def __init__(
        self, in_keys: Labels, num_features: int, out_properties: List[Labels]
    ) -> None:
        # hardcoded for now, but could be a hyperparameter
        activation_function = torch.nn.SiLU()

        # Build a neural network for each species. 1 layer for now.
        nns_per_species = []
        for _ in in_keys:
            nns_per_species.append(
                torch.nn.Sequential(
                    torch.nn.Linear(num_features, num_features, bias=False),
                    activation_function,
                )
            )

        super().__init__(in_keys, nns_per_species, out_properties)
        self.activation_function = activation_function


def concatenate_structures(
    systems: List[System], neighbor_list_options: NeighborListOptions
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """
    Concatenate a list of systems into a single batch.

    :param systems: List of systems to concatenate.
    :param neighbor_list_options: Options for the neighbor list.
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

        assert len(system.known_neighbor_lists()) >= 1, "no neighbor list found"
        neighbor_list = system.get_neighbor_list(neighbor_list_options)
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


class SoapBpnn(ModelInterface[ModelHypers]):
    __checkpoint_version__ = 12
    __supported_devices__ = ["cuda", "cpu"]
    __supported_dtypes__ = [torch.float32, torch.float64]
    __default_metadata__ = ModelMetadata(
        references={
            "implementation": [
                "torch-spex: https://github.com/lab-cosmo/torch-spex",
            ],
            "architecture": [
                "SOAP: https://doi.org/10.1002/qua.24927",
                "BPNN: https://link.aps.org/doi/10.1103/PhysRevLett.98.146401",
            ],
        }
    )

    neighbors_species_labels: Labels
    center_type_labels: Labels
    single_label: Labels
    _feature_labels: Labels
    key_labels: Dict[str, Labels]
    property_labels: Dict[str, List[Labels]]

    def __init__(self, hypers: ModelHypers, dataset_info: DatasetInfo) -> None:
        super().__init__(hypers, dataset_info, self.__default_metadata__)
        check_no_atom_pair_targets(dataset_info.targets, self.__class__.__name__)

        # The following hyperparameter toggles between the "modern" and "legacy"
        # implementations of SOAP-BPNN. While the latter uses uses orthogonal spaces
        # to represent chemical species (both center and neighbor species), the former
        # uses embeddings.
        self.legacy = self.hypers["legacy"]

        self.atomic_types = dataset_info.atomic_types
        self.requested_nl = NeighborListOptions(
            cutoff=self.hypers["soap"]["cutoff"]["radius"],
            full_list=True,
            strict=True,
        )

        if not self.legacy:
            species_to_species_index = torch.empty(
                max(self.atomic_types) + 1, dtype=torch.long
            )
            species_to_species_index[torch.tensor(self.atomic_types)] = torch.arange(
                len(self.atomic_types)
            )
            self.register_buffer(
                "species_to_species_index", species_to_species_index, persistent=False
            )
        else:
            self.species_to_species_index = torch.zeros(1)  # for torchscript

        species: Dict[str, Any]  # make mypy happy
        if self.legacy:
            species = {"Orthogonal": {"species": self.atomic_types}}
        else:
            # hardcoded to 4 (the literature would suggest 4 is enough)
            species = {
                "Alchemical": {
                    "pseudo_species": 4,
                    "total_species": len(self.atomic_types),
                }
            }
        spex_soap_hypers = {
            "cutoff": self.hypers["soap"]["cutoff"]["radius"],
            "max_angular": self.hypers["soap"]["max_angular"],
            "radial": {
                "LaplacianEigenstates": {
                    "max_radial": self.hypers["soap"]["max_radial"],
                }
            },
            "angular": "SphericalHarmonics",
            "cutoff_function": {
                "ShiftedCosine": {"width": self.hypers["soap"]["cutoff"]["width"]}
            },
            "species": species,
        }
        self.soap_calculator = SoapPowerSpectrum(**spex_soap_hypers)  # type: ignore
        soap_size = self.soap_calculator.shape

        if not self.legacy:
            # register center encoding
            self.center_encoding = torch.nn.Embedding(
                num_embeddings=len(self.atomic_types),
                embedding_dim=soap_size,
            )
        else:
            self.center_encoding = torch.nn.Identity()

        hypers_bpnn = {**self.hypers["bpnn"]}
        hypers_bpnn["input_size"] = soap_size

        # define one layernorm for tensors and one for tensormaps (for torchscript)
        if hypers_bpnn["layernorm"]:
            if not self.legacy:
                self.layernorm_for_tensors = torch.nn.LayerNorm(soap_size)
                self.layernorm = Identity()
            else:
                self.layernorm_for_tensors = torch.nn.Identity()
                self.layernorm = LayerNormMap(self.atomic_types, soap_size)
        else:
            self.layernorm_for_tensors = torch.nn.Identity()
            self.layernorm = Identity()

        if not self.legacy:
            module_list: List[torch.nn.Module] = []
            if self.hypers["bpnn"]["num_hidden_layers"] > 0:
                module_list.append(
                    torch.nn.Linear(
                        hypers_bpnn["input_size"],
                        hypers_bpnn["num_neurons_per_layer"],
                        bias=False,
                    )
                )
                module_list.append(torch.nn.SiLU())
                for _ in range(cast(int, hypers_bpnn["num_hidden_layers"]) - 1):
                    module_list.append(
                        torch.nn.Linear(
                            hypers_bpnn["num_neurons_per_layer"],
                            hypers_bpnn["num_neurons_per_layer"],
                            bias=False,
                        )
                    )
                    module_list.append(torch.nn.SiLU())
            self.bpnn_for_tensors = torch.nn.Sequential(*module_list)
            self.bpnn = Identity()
        else:
            self.bpnn_for_tensors = torch.nn.Identity()
            self.bpnn = MLPMap(self.atomic_types, hypers_bpnn)

        self.register_buffer(
            "neighbors_species_labels",
            Labels(
                names=["neighbor_1_type", "neighbor_2_type"],
                values=torch.combinations(
                    torch.tensor(self.atomic_types, dtype=torch.int),
                    with_replacement=True,
                ),
            ),
            persistent=False,
        )
        self.register_buffer(
            "center_type_labels",
            Labels(
                names=["center_type"],
                values=torch.tensor(self.atomic_types).reshape(-1, 1),
            ),
            persistent=False,
        )

        if hypers_bpnn["num_hidden_layers"] == 0:
            self.n_inputs_last_layer = soap_size
        else:
            self.n_inputs_last_layer = hypers_bpnn["num_neurons_per_layer"]

        # long-range module
        if self.hypers["long_range"]["enable"]:
            self.long_range = True
            self.long_range_featurizer = LongRangeFeaturizer(
                self.hypers["long_range"],
                self.n_inputs_last_layer,
                self.requested_nl,
            )
        else:
            self.long_range = False
            self.long_range_featurizer = DummyLongRangeFeaturizer()  # for torchscript

        # the model is always capable of outputting the internal features
        # the legacy model has one last layer for each atomic type, which reads its
        # own copy of the features
        self.num_features = self.n_inputs_last_layer
        if self.legacy:
            self.num_features *= len(self.atomic_types)
        self.outputs: Dict[str, TargetInfo] = {
            "feature": get_features_info(
                self.num_features, description="internal features"
            )
        }

        self.register_buffer("single_label", Labels.single(), persistent=False)
        self.register_buffer(
            "_feature_labels",
            Labels(
                names=["feature"],
                values=torch.arange(self.n_inputs_last_layer).unsqueeze(1),
            ),
            persistent=False,
        )

        self.register_buffer("key_labels", {}, persistent=False)
        self.register_buffer("property_labels", {}, persistent=False)

        self.heads = torch.nn.ModuleDict({})
        self.head_types = self.hypers["heads"]
        self.last_layers = torch.nn.ModuleDict({})
        for target_name, target in dataset_info.targets.items():
            self._add_output(target_name, target)

    def supported_outputs(self) -> Dict[str, TargetInfo]:
        return self.outputs

    def restart(
        self,
        dataset_info: DatasetInfo,
        model_hypers: Optional[Mapping[str, Any]] = None,
    ) -> "SoapBpnn":

        if model_hypers is not None:
            default_hypers = get_default_hypers("soap_bpnn")["model"]
            raise_if_hypers_mismatch(
                self.hypers, model_hypers, default_hypers=default_hypers
            )

        # merge old and new dataset info
        merged_info = self.dataset_info.union(dataset_info)
        new_atomic_types = [
            at for at in merged_info.atomic_types if at not in self.atomic_types
        ]
        new_targets = {
            key: value
            for key, value in merged_info.targets.items()
            if key not in self.dataset_info.targets
        }

        if len(new_atomic_types) > 0:
            raise ValueError(
                f"New atomic types found in the dataset: {new_atomic_types}. "
                "The SOAP-BPNN model does not support adding new atomic types."
            )

        # register new outputs as new last layers
        for target_name in new_targets:
            self._add_output(target_name, dataset_info.targets[target_name])

        self.dataset_info = merged_info

        return self

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        device = systems[0].positions.device

        # initialize the return dictionary
        return_dict: Dict[str, TensorMap] = {}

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

        if not self.legacy:
            species = self.species_to_species_index[species]

        soap_features = self.soap_calculator(
            interatomic_vectors,
            centers,
            neighbors,
            species,
            sample_values[:, 0],
            sample_values[:, 1],
        )

        if not self.legacy:
            # encode center types
            soap_features = TensorMap(
                keys=soap_features.keys,
                blocks=[
                    TensorBlock(
                        values=block.values * self.center_encoding(species),
                        samples=block.samples,
                        components=block.components,
                        properties=block.properties,
                    )
                    for block in soap_features.blocks()
                ],
            )

        if selected_atoms is not None:
            soap_features = mts.slice(soap_features, "samples", selected_atoms)

        device = soap_features.block(0).values.device

        if not self.legacy:
            soap_features_tensor = soap_features.block(0).values
            soap_features_tensor = self.layernorm_for_tensors(soap_features_tensor)
        else:
            soap_features_tensor = torch.zeros(1)  # for torchscript
            soap_features = self.layernorm(soap_features)

        if not self.legacy:
            values = self.bpnn_for_tensors(soap_features_tensor)
            soap_block = soap_features.block()
            features = TensorMap(
                keys=soap_features.keys,
                blocks=[
                    TensorBlock(
                        values=values,
                        samples=soap_block.samples,
                        components=soap_block.components,
                        properties=self._feature_labels,
                    )
                ],
            )
        else:
            features = self.bpnn(soap_features)

        if self.long_range:
            if not self.legacy:
                features_block = features.block()
                distances = torch.sqrt(torch.sum(interatomic_vectors**2, dim=-1))
                long_range_features_tensor = self.long_range_featurizer(
                    systems, features_block.values, distances
                )
                long_range_features = TensorMap(
                    keys=features.keys,
                    blocks=[
                        TensorBlock(
                            values=long_range_features_tensor,
                            samples=features_block.samples,
                            components=features_block.components,
                            properties=self._feature_labels,
                        )
                    ],
                )
            else:
                # slightly painful because:
                # - the features are split per center type
                # - we have to recompute the edge vectors again outside of featomic
                #   (TODO: this is not true anymore due to torch-spex, to be optimized)

                # first, send center_type to the samples dimension and make sure the
                # ordering is the same as in the systems
                merged_features = (
                    mts.sort(features.keys_to_samples("center_type"), axes="samples")
                    .block()
                    .values
                )

                distances = torch.sqrt(torch.sum(interatomic_vectors**2, dim=-1))

                long_range_features_tensor = self.long_range_featurizer(
                    systems, merged_features, distances
                )

                # also sort the original features to avoid problems
                features = mts.sort(features, axes="samples")

                # split the long-range features back to center types
                center_types = torch.concatenate([system.types for system in systems])
                long_range_features = TensorMap(
                    keys=features.keys,
                    blocks=[
                        TensorBlock(
                            values=long_range_features_tensor[
                                center_types == center_type
                            ],
                            samples=features.block(
                                {"center_type": int(center_type)}
                            ).samples,
                            components=features.block(
                                {"center_type": int(center_type)}
                            ).components,
                            properties=features.block(
                                {"center_type": int(center_type)}
                            ).properties,
                        )
                        for center_type in features.keys.column("center_type")
                    ],
                )

            # combine short- and long-range features
            features = mts.add(features, long_range_features)

        # output the hidden features, if requested:
        if "feature" in outputs:
            return_dict["feature"] = self._format_features_output(
                features, outputs["feature"].sample_kind
            )

        features_by_output: Dict[str, TensorMap] = {}
        for output_name, head in self.heads.items():
            features_by_output[output_name] = head(features)

        # output the last-layer features for the outputs, if requested:
        for output_name in outputs.keys():
            if not (
                output_name.startswith("mtt::aux::")
                and output_name.endswith("_last_layer_features")
            ):
                continue
            base_name = output_name.replace("mtt::aux::", "").replace(
                "_last_layer_features", ""
            )
            # the corresponding output could be base_name or mtt::base_name
            if (
                f"mtt::{base_name}" not in features_by_output
                and base_name not in features_by_output
            ):
                raise ValueError(
                    f"Features {output_name} can only be requested "
                    f"if the corresponding output {base_name} is also requested."
                )
            if f"mtt::{base_name}" in features_by_output:
                base_name = f"mtt::{base_name}"
            return_dict[output_name] = self._format_features_output(
                features_by_output[base_name], outputs[output_name].sample_kind
            )

        # Pre-compute sorting indices for legacy keys_to_samples (shared across
        # all outputs since the per-species block structure is identical).
        legacy_sorting_indices = torch.tensor(0, device=device)
        legacy_sorted_samples = torch.tensor(0, device=device)
        if self.legacy:
            system_offsets = torch.cat(
                [
                    torch.tensor([0], device=device),
                    torch.cumsum(system_sizes_tensor, dim=0)[:-1],
                ]
            )
            all_samples = torch.concatenate(
                [b.samples.values for b in features.blocks()]
            )
            all_system_indices = all_samples[:, 0]
            all_atom_indices = all_samples[:, 1]
            overall_atom_indices = system_offsets[all_system_indices] + all_atom_indices
            legacy_sorting_indices = torch.argsort(overall_atom_indices)
            legacy_sorted_samples = torch.stack(
                [
                    all_system_indices[legacy_sorting_indices],
                    all_atom_indices[legacy_sorting_indices],
                ],
                dim=1,
            )

        atomic_properties: Dict[str, TensorMap] = {}
        for output_name, output_layers in self.last_layers.items():
            if output_name in outputs:
                blocks: List[TensorBlock] = []
                for layer_idx, output_layer in enumerate(output_layers.values()):
                    atomic_property = output_layer(features_by_output[output_name])
                    if self.legacy:
                        atomic_property = self._legacy_keys_to_samples(
                            atomic_property,
                            legacy_sorting_indices,
                            legacy_sorted_samples,
                        )
                    blocks.append(
                        TensorBlock(
                            atomic_property.block().values,
                            atomic_property.block().samples,
                            [],
                            self.property_labels[output_name][layer_idx],
                        )
                    )
                atomic_properties[output_name] = TensorMap(
                    self.key_labels[output_name], blocks
                )

        for output_name, atomic_property in atomic_properties.items():
            if outputs[output_name].sample_kind == "atom":
                return_dict[output_name] = atomic_property
            else:
                # sum the atomic property to get the total property
                return_dict[output_name] = sum_over_atoms(atomic_property)

        return return_dict

    def _format_features_output(
        self,
        features: TensorMap,
        sample_kind: str,
    ) -> TensorMap:
        """Format internal features for output.

        Handles the legacy keys_to_properties merge, optional sum over atoms,
        and legacy center_type removal from properties.

        :param features: the internal features to format
        :param sample_kind: sample kind for the output.
        :return: the formatted features TensorMap
        """
        if self.legacy:
            out = features.keys_to_properties(self.center_type_labels)
        else:
            out = features
        if sample_kind == "system":
            out = sum_over_atoms(out)
        if self.legacy:
            out = _remove_center_type_from_properties(out)
        return out

    def _legacy_keys_to_samples(
        self,
        invariant_coefficients: TensorMap,
        sorting_indices: torch.Tensor,
        sorted_sample_values: torch.Tensor,
    ) -> TensorMap:
        """Merge per-species blocks into a single block sorted by atom order.

        This is an optimized equivalent of
        ``invariant_coefficients.keys_to_samples("center_type")``.

        :param invariant_coefficients: the input TensorMap with keys to merge
        :param sorting_indices: pre-computed argsort indices (shared across outputs)
        :param sorted_sample_values: pre-computed sorted [system, atom] indices
        :return: the output TensorMap with merged blocks and keys moved to samples
        """
        all_values = torch.concatenate(
            [b.values for b in invariant_coefficients.blocks()]
        )
        all_values = all_values[sorting_indices]
        return TensorMap(
            keys=self.single_label,
            blocks=[
                TensorBlock(
                    values=all_values,
                    samples=Labels(
                        names=["system", "atom"],
                        values=sorted_sample_values,
                    ),
                    components=[],
                    properties=invariant_coefficients.block(0).properties,
                )
            ],
        )

    def requested_neighbor_lists(
        self,
    ) -> List[NeighborListOptions]:
        return [self.requested_nl]

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint: Dict[str, Any],
        context: Literal["restart", "finetune", "export"],
    ) -> "SoapBpnn":
        if context == "restart":
            logging.info(f"Using latest model from epoch {checkpoint['epoch']}")
            model_state_dict = checkpoint["model_state_dict"]
        elif context in {"finetune", "export"}:
            logging.info(f"Using best model from epoch {checkpoint['best_epoch']}")
            model_state_dict = checkpoint["best_model_state_dict"]
        else:
            raise ValueError("Unknown context tag for checkpoint loading!")

        # Create the model
        model_data = checkpoint["model_data"]
        model = cls(
            hypers=model_data["model_hypers"],
            dataset_info=model_data["dataset_info"],
        )
        iterator = iter(model_state_dict.keys())
        while True:
            key = next(iterator)
            if key.endswith("weight"):
                break
        dtype = model_state_dict[key].dtype
        model.to(dtype).load_state_dict(model_state_dict)

        # Loading the metadata from the checkpoint
        model.metadata = merge_metadata(model.metadata, checkpoint.get("metadata"))

        return model

    def export(self, metadata: Optional[ModelMetadata] = None) -> AtomisticModel:
        dtype = next(self.parameters()).dtype
        if dtype not in self.__supported_dtypes__:
            raise ValueError(f"unsupported dtype {self.dtype} for SoapBpnn")

        # Make sure the model is all in the same dtype
        self.to(dtype)

        if self.long_range:
            interaction_range = torch.inf
        else:
            interaction_range = self.hypers["soap"]["cutoff"]["radius"]

        capabilities = ModelCapabilities(
            outputs={
                name: info.to_model_output(sample_kind="atom")
                for name, info in self.outputs.items()
            },
            atomic_types=self.atomic_types,
            interaction_range=interaction_range,
            length_unit=self.dataset_info.length_unit,
            supported_devices=self.__supported_devices__,
            dtype=dtype_to_str(dtype),
        )

        metadata = merge_metadata(self.metadata, metadata)

        return AtomisticModel(self.eval(), metadata, capabilities)

    def _add_output(self, target_name: str, target: TargetInfo) -> None:
        if not target.is_scalar:
            raise ValueError(
                "SOAP-BPNN only supports scalar targets. Tensorial targets such as "
                f"'{target_name}' can be predicted with the 'tensor_basis' extender."
            )

        if target_name not in self.head_types:  # default to linear head
            self.heads[target_name] = Identity()
        elif self.head_types[target_name] == "mlp":
            self.heads[target_name] = MLPHeadMap(
                in_keys=Labels(
                    "center_type",
                    values=torch.tensor(self.atomic_types).reshape(-1, 1),
                ),
                num_features=self.n_inputs_last_layer,
                out_properties=[
                    Labels(
                        names=["property"],
                        values=torch.arange(self.n_inputs_last_layer).reshape(-1, 1),
                    )
                    for _ in self.atomic_types
                ],
            )
        elif self.head_types[target_name] == "linear":
            self.heads[target_name] = Identity()
        else:
            raise ValueError(
                f"Unsupported head type {self.head_types[target_name]} "
                f"for target {target_name}"
            )

        ll_features_name = (
            f"mtt::aux::{target_name.replace('mtt::', '')}_last_layer_features"
        )
        self.outputs[ll_features_name] = get_features_info(
            self.num_features,
            description=f"last layer features for {target_name}",
        )

        # last linear layers, one per block
        self.last_layers[target_name] = torch.nn.ModuleDict({})
        for key, block in target.layout.items():
            dict_key = target_name
            for n, k in zip(key.names, key.values, strict=True):
                dict_key += f"_{n}_{int(k)}"
            out_properties = Labels.range("property", len(block.properties.values))
            if self.legacy:
                in_keys = Labels(
                    "center_type",
                    values=torch.tensor(self.atomic_types).reshape(-1, 1),
                )
                out_properties_list = [out_properties for _ in self.atomic_types]
            else:
                in_keys = Labels.single()
                out_properties_list = [out_properties]
            self.last_layers[target_name][dict_key] = LinearMap(
                in_keys=in_keys,
                in_features=self.n_inputs_last_layer,
                out_features=len(block.properties.values),
                bias=False,
                out_properties=out_properties_list,
            )

        self.key_labels[target_name] = target.layout.keys
        self.property_labels[target_name] = [
            block.properties for block in target.layout.blocks()
        ]

        self.outputs[target_name] = target

    @classmethod
    def upgrade_checkpoint(
        cls, checkpoint: Dict, version: Optional[int] = None
    ) -> dict[str, Any]:
        return common_upgrade_checkpoint(
            checkpoint, version, cls.__checkpoint_version__, "model", checkpoints
        )

    def get_checkpoint(
        self, best_model_state_dict: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        model_state_dict = self.state_dict()
        checkpoint = {
            "architecture_name": "soap_bpnn",
            "model_ckpt_version": self.__checkpoint_version__,
            "metadata": self.metadata,
            "model_data": {
                "model_hypers": self.hypers,
                "dataset_info": self.dataset_info,
            },
            "epoch": None,
            "best_epoch": None,
            "model_state_dict": model_state_dict,
            "best_model_state_dict": best_model_state_dict or model_state_dict,
        }
        return checkpoint


def _remove_center_type_from_properties(tensor_map: TensorMap) -> TensorMap:
    new_blocks: List[TensorBlock] = []
    for block in tensor_map.blocks():
        new_blocks.append(
            TensorBlock(
                values=block.values,
                samples=block.samples,
                components=block.components,
                properties=Labels(
                    names=["feature"],
                    values=torch.arange(
                        block.values.shape[-1], device=block.values.device
                    ).reshape(-1, 1),
                    assume_unique=True,
                ),
            )
        )
    return TensorMap(keys=tensor_map.keys, blocks=new_blocks)
