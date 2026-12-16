import logging
import typing
import warnings
from collections.abc import Mapping
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import metatensor.torch as mts
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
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
from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.data.atom_pair_helpers import (
    check_no_atom_pair_targets,
    get_pair_sample_labels,
)
from metatrain.utils.data.target_info import (
    get_features_info,
    get_generic_target_info,
)
from metatrain.utils.dtype import dtype_to_str
from metatrain.utils.hypers import raise_if_hypers_mismatch
from metatrain.utils.long_range import DummyLongRangeFeaturizer, LongRangeFeaturizer
from metatrain.utils.metadata import merge_metadata
from metatrain.utils.sum_over_atoms import sum_over_atoms

from . import checkpoints
from .documentation import ModelHypers
from .modules.adaptive_cutoff import check_num_neighbors_adaptive
from .modules.backend import PER_TARGET_HYPERS, PETBackend, resolve_per_target
from .modules.diagnostic import (
    DIAGNOSTIC_PREFIX,
    FEATURIZER_INPUT_NAMES,
    create_diagnostic_feature_tensormap,
    prepare_diagnostic_handles,
    standardize_featurizer_input_tensor,
)
from .modules.finetuning import apply_finetuning_strategy
from .modules.structures import concatenate_structures


AVAILABLE_FEATURIZERS = typing.get_args(ModelHypers.__annotations__["featurizer_type"])


class PET(ModelInterface[ModelHypers]):
    """
    Metatrain-native implementation of the PET architecture.

    Originally proposed in work (https://arxiv.org/abs/2305.19302v3),
    and published in the `pet` package (https://github.com/spozdn/pet).

    :param hypers: Hyperparameters for the PET model. See the documentation for details.
    :param dataset_info: Information about the dataset, including atomic types and
        targets.
    """

    __checkpoint_version__ = 21
    __supported_devices__ = ["cuda", "cpu"]
    __supported_dtypes__ = [torch.float32, torch.float64]
    __default_metadata__ = ModelMetadata(
        references={"architecture": ["https://arxiv.org/abs/2305.19302v3"]}
    )
    single_label: Labels
    key_labels: Dict[str, Labels]
    last_layer_features_properties: Dict[str, Labels]
    property_labels: Dict[str, List[Labels]]
    component_labels: Dict[str, List[List[Labels]]]

    def __init__(self, hypers: ModelHypers, dataset_info: DatasetInfo) -> None:
        super().__init__(hypers, dataset_info, self.__default_metadata__)
        check_no_atom_pair_targets(dataset_info.targets, self.__class__.__name__)

        # Cache the hyperparameters that PET itself (as opposed to the pure-PyTorch
        # backend) needs. The remaining hyperparameters are cached on ``self.backend``.
        self.cutoff = float(self.hypers["cutoff"])
        self.d_node = self.hypers["d_node"]
        self.num_gnn_layers = self.hypers["num_gnn_layers"]
        self.featurizer_type = self.hypers["featurizer_type"]

        self.atomic_types = dataset_info.atomic_types
        nl_is_strict = bool(self.hypers["long_range"]["enable"])
        self.requested_nl = NeighborListOptions(
            cutoff=self.cutoff,
            full_list=True,
            strict=nl_is_strict,
        )
        if self.featurizer_type not in AVAILABLE_FEATURIZERS:
            raise ValueError(
                f"Unknown featurizer type: {self.featurizer_type}. "
                f"Available options are: {AVAILABLE_FEATURIZERS}"
            )

        # Pure-PyTorch backend owning all the learnable submodules and the
        # structure-preprocessing / featurization / prediction logic. It is
        # registered first so that ``backend.species_to_species_index`` remains the
        # first entry of the ``state_dict`` (relied upon by ``load_checkpoint``).
        self.backend = PETBackend(self.hypers, self.atomic_types)
        # check the targets of the adaptive cutoff, and set them in the backend
        self.set_num_neighbors_adaptive(
            self.hypers["num_neighbors_adaptive"],
            self.hypers["variable_num_neighbors_adaptive"],
        )
        self.num_readout_layers = self.backend.num_readout_layers
        self.system_conditioning = self.backend.system_conditioning

        # the model is always capable of outputting the internal features: the node
        # and edge features of each readout layer
        self.outputs: Dict[str, TargetInfo] = {
            "feature": get_features_info(
                self.num_readout_layers * (self.backend.d_node + self.backend.d_pet),
                description="internal features",
            ),
            "mtt::aux::cutoff_stats": get_generic_target_info(
                "property",
                {
                    "quantity": "",
                    "unit": "",
                    "type": "scalar",
                    "num_subtargets": 2,
                    "sample_kind": "atom",
                    "description": (
                        "Per-atom adaptive-cutoff diagnostics: column 0 = "
                        "atomic_cutoff, column 1 = num_neighbors. If requested per "
                        "structure, averages across all atoms are returned."
                    ),
                },
            ),
        }

        self.register_buffer("key_labels", {}, persistent=False)
        self.register_buffer("property_labels", {}, persistent=False)
        self.register_buffer("component_labels", {}, persistent=False)
        self.register_buffer("last_layer_features_properties", {}, persistent=False)

        self.output_shapes: Dict[str, Dict[str, List[int]]] = {}
        self.target_names: List[str] = []
        for target_name, target_info in dataset_info.targets.items():
            self.target_names.append(target_name)
            self._add_output(target_name, target_info)

        # long-range module
        if self.hypers["long_range"]["enable"]:
            self.long_range = True
            if not self.hypers["long_range"]["use_ewald"]:
                warnings.warn(
                    "Training PET with the LongRangeFeaturizer initialized "
                    "with `use_ewald=False` causes instabilities during training. "
                    "The `use_ewald` variable will be force-switched to `True`. "
                    "during training.",
                    UserWarning,
                    stacklevel=2,
                )
            self.long_range_featurizer = LongRangeFeaturizer(
                hypers=self.hypers["long_range"],
                feature_dim=self.d_node,
                neighbor_list_options=self.requested_nl,
            )
        else:
            self.long_range = False
            self.long_range_featurizer = DummyLongRangeFeaturizer()  # for torchscript

        self.register_buffer("single_label", Labels.single())
        self.finetune_config: Dict[str, Any] = {}

    def supported_outputs(self) -> Dict[str, TargetInfo]:
        return self.outputs

    def set_num_neighbors_adaptive(
        self,
        num_neighbors_adaptive: Optional[int],
        variable_num_neighbors_adaptive: Optional[List[int]] = None,
    ) -> None:
        """Check and set the target numbers of neighbors of the adaptive cutoff.

        They do not affect the model parameters, so they can also be changed after
        training, e.g. to evaluate a model at a different number of neighbors. The
        values are cached by the backend and stored in the hyperparameters, and so in
        the checkpoints and exported models. The adaptive cutoff itself can not be
        switched on or off.

        :param num_neighbors_adaptive: The target number of neighbors used outside of
            training (validation, evaluation, exported models), and during training
            when ``variable_num_neighbors_adaptive`` is ``None``. ``None`` if the model
            does not use the adaptive cutoff.
        :param variable_num_neighbors_adaptive: The ``[low, high]`` range from which
            the target is sampled during training, or ``None``.
        """
        check_num_neighbors_adaptive(
            num_neighbors_adaptive,
            variable_num_neighbors_adaptive,
            adaptive_cutoff=self.hypers["num_neighbors_adaptive"] is not None,
        )
        self.backend._set_num_neighbors_adaptive(
            num_neighbors_adaptive, variable_num_neighbors_adaptive
        )
        self.hypers["num_neighbors_adaptive"] = num_neighbors_adaptive
        # stored as the ``[low, high]`` list of ints of the backend, even if given
        # as a tuple
        self.hypers["variable_num_neighbors_adaptive"] = (
            self.backend.variable_num_neighbors
        )

    def restart(
        self,
        dataset_info: DatasetInfo,
        model_hypers: Optional[Mapping[str, Any]] = None,
    ) -> "PET":
        if model_hypers is not None:
            default_hypers = get_default_hypers("pet")["model"]
            model_hypers = dict(model_hypers)
            hypers = cast(Dict[str, Any], self.hypers)
            for name, default in PER_TARGET_HYPERS.items():
                if name not in model_hypers:
                    continue
                old = {
                    target: resolve_per_target(hypers[name], target, default)
                    for target in self.dataset_info.targets
                }
                new = {
                    target: resolve_per_target(model_hypers[name], target, default)
                    for target in list(old) + list(dataset_info.targets)
                }
                if all(new[target] == value for target, value in old.items()):
                    # a global value and a per-target dict can describe the same
                    # model: keep what the existing targets have, and let the new
                    # targets follow the new hypers
                    hypers[name] = new
                    setattr(self.backend, name, new)
                    model_hypers[name] = new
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
                "The PET model does not support adding new atomic types."
            )

        # register new outputs as new last layers
        for target_name in new_targets:
            self.target_names.append(target_name)
            self._add_output(target_name, dataset_info.targets[target_name])

        self.dataset_info = merged_info

        return self

    def requested_neighbor_lists(self) -> List[NeighborListOptions]:
        return [self.requested_nl]

    def requested_inputs(self) -> Dict[str, ModelOutput]:
        if self.system_conditioning is not None:
            return {
                key: ModelOutput(unit="", sample_kind="system")
                for key in self.system_conditioning.required_data_keys
            }
        return {}

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        """
        Forward pass of the PET model.

        The forward pass processes atomic systems through multiple stages to produce
        predictions for the requested outputs. The computation follows a graph neural
        network architecture with attention-based message passing.

        **Stage 0: Input Preparation**

        The input systems are first converted into a batched representation containing:

        - `element_indices_nodes` [n_atoms]: Atomic species of the central atoms
        - `element_indices_neighbors` [n_atoms, max_num_neighbors]: Atomic species of
          neighboring atoms
        - `edge_vectors` [n_atoms, max_num_neighbors, 3]: Cartesian edge vectors
          between central atoms and their neighbors
        - `padding_mask` [n_atoms, max_num_neighbors]: Mask indicating real vs padded
          neighbors
        - `reverse_neighbor_index` [n_atoms * max_num_neighbors]: Index of the ji edge
          for each ij edge, once the edges are flattened into an array whose first
          dimension is n_atoms * max_num_neighbors
        - `system_indices` [n_atoms]: System index for each central atom
        - `sample_labels` [n_atoms, 2]: Metatensor Labels containing indices of each
          atom in each system

        **Stage 1: Feature Computation via GNN Layers**

        Node and edge representations are computed by iterating through the GNN layers
        following one of two featurization strategies:

        - **Feedforward featurization**: Features are propagated through all
          `num_gnn_layers` GNN layers sequentially, using only the final layer outputs
          for readout. At each layer, forward and reversed edge messages are combined
          using combination MLPs to enable bidirectional information flow.

        - **Residual featurization**: Intermediate node and edge features from each
          GNN layer are saved and used during readout. Edge messages between layers are
          averaged to maintain information from all hops.

        During this stage, the model:

        - Embeds atomic species into learned node and edge representations
        - Applies Cartesian transformer layers to update features via attention
        - Uses reversed neighbor lists to enable bidirectional message passing, where
          the new input message from atom `j` to atom `i` in GNN layer N+1 is the
          reversed message from atom `i` to atom `j` in GNN layer N
        - Applies cutoff functions to weight interactions by distance

        If the long-range module is enabled, electrostatic features computed via Ewald
        summation (during training) or Particle-Particle Particle Mesh Ewald (P3M)
        (during evaluation) are added to the node features from each GNN layer.

        **Stage 2: Intermediate Feature Output (Optional)**

        If "feature" is requested in the outputs, node and edge features from all
        layers are concatenated to produce intermediate representations. Edge features
        are summed over neighbors with cutoff weighting to obtain per-node
        contributions. This output can be used for transfer learning or analysis.

        **Stage 3: Last Layer Feature Computation**

        For each requested output, output-specific heads (shallow MLPs with two linear
        layers and SiLU activations) are applied to both node and edge features from
        each GNN layer. This produces last layer features that are specialized for each
        prediction target. These features can be optionally returned as auxiliary
        outputs (e.g., "mtt::aux::energy_last_layer_features") for analysis or
        transfer learning.

        **Stage 4: Atomic Predictions**

        Final linear layers are applied to the last layer features to produce per-atom
        predictions for each requested output:

        - Node and edge last layer features are processed through separate linear
          layers for each output block
        - Contributions from all GNN layers are summed
        - Edge contributions are summed over neighbors with cutoff weighting
        - For rank-2 Cartesian tensors (e.g., stress), predictions are symmetrized and
          normalized by cell volume
        - Multiple tensor blocks per output are handled independently

        **Post-processing (Evaluation Only)**

        During evaluation (not training), the following transformations are applied:

        1. **Scaling**: Predictions are scaled using learned or configured scale
           factors
        2. **Additive contributions**: Composition model and optional ZBL repulsion
           contributions are added to the predictions

        :param systems: List of `metatomic.torch.System` objects to process. Each
            system should contain atomic positions, species, and cell information, with
            neighbor lists computed according to `requested_neighbor_lists()`.
        :param outputs: Dictionary of requested outputs in the format
            {output_name: ModelOutput(...)}. The model supports:

            - Target properties (energy, forces, stress, etc.)
            - "feature": intermediate representations from Stage 2
            - Auxiliary last layer features (e.g.,
              "mtt::aux::energy_last_layer_features")

        :param selected_atoms: Optional `metatensor.torch.Labels` object specifying a
            subset of atoms for which to compute outputs. If `None`, all atoms are
            included. This is useful for computing properties for specific atomic
            environments.
        :return: Dictionary of `metatensor.torch.TensorMap` objects containing the
            requested outputs. Each TensorMap contains per-atom or per-structure
            predictions (depending on the ModelOutput configuration) with appropriate
            metatensor metadata (samples, components, properties).
        """
        device = systems[0].device
        return_dict: Dict[str, TensorMap] = {}
        nl_options = self.requested_neighbor_lists()[0]

        with torch.profiler.record_function("PET::concatenate_structures"):
            # **Stage 0: Input Preparation**
            # Read the metatomic ``System`` objects into plain tensors. Everything
            # downstream of this point is pure-PyTorch and handled by ``self.backend``.
            (
                positions,
                centers,
                neighbors,
                species,
                cells,
                cell_shifts,
                cell_contributions,
                system_indices,
                sample_labels,
            ) = concatenate_structures(systems, nl_options)

        with torch.profiler.record_function("PET::backend::preprocess"):
            batch_data = self.backend.preprocess(
                positions,
                centers,
                neighbors,
                species,
                cell_contributions,
                cell_shifts,
                system_indices,
                len(systems),
            )

        # ===== BEGIN DIAGNOSTIC-RELATED BLOCK
        # optional diagnostic token capture by registering temporary module hooks
        _diagnostic_pair_labels: Optional[Labels] = None
        _diagnostic_handles: List[Any] = []
        # Hooks on the edge last layers capture their per-edge outputs, so these
        # layers must then be applied before pooling over neighbors.
        _per_edge_last_layers = False
        if (not torch.jit.is_scripting()) and (not torch.jit.is_tracing()):
            _per_edge_last_layers = any(
                k.startswith(DIAGNOSTIC_PREFIX + "edge_last_layers") for k in outputs
            )
            if any(k.startswith(DIAGNOSTIC_PREFIX) for k in outputs):
                _diagnostic_pair_labels = get_pair_sample_labels(
                    sample_labels,
                    batch_data["centers"],
                    batch_data["neighbors"],
                    batch_data["cell_shifts"],
                )
                _diagnostic_handles = prepare_diagnostic_handles(
                    self,
                    outputs,
                    return_dict,
                    batch_data["centers"],
                    batch_data["nef_to_edges_neighbor"],
                    sample_labels,
                    _diagnostic_pair_labels,
                )
        # ===== END DIAGNOSTIC-RELATED BLOCK

        if "mtt::aux::cutoff_stats" in outputs:
            with torch.profiler.record_function("PET::_get_cutoff_stats"):
                return_dict["mtt::aux::cutoff_stats"] = self._get_cutoff_stats(
                    batch_data["atomic_cutoffs_stats"],
                    batch_data["padding_mask"],
                    sample_labels,
                    selected_atoms,
                    outputs["mtt::aux::cutoff_stats"].sample_kind,
                )

        with torch.profiler.record_function("PET::backend::compute_features"):
            # **Stage 1: Feature Computation via GNN Layers**

            if self.system_conditioning is not None:
                charges, spin_multiplicities = _extract_charge_spin_multiplicity(
                    systems, device
                )
                self.system_conditioning.validate(charges, spin_multiplicities)
                batch_data["charge"] = charges
                batch_data["spin_multiplicity"] = spin_multiplicities
                batch_data["system_indices"] = system_indices

            # ===== BEGIN DIAGNOSTIC-RELATED BLOCK
            # Allow direct diagnostic capture of raw featurizer input tensors (e.g.
            # ``mtt::feature::edge_vectors``).  These are handled explicitly here rather
            # than via hooks because they are plain tensors, not module outputs.
            if (not torch.jit.is_scripting()) and (not torch.jit.is_tracing()):
                if _diagnostic_pair_labels is not None:
                    for name in FEATURIZER_INPUT_NAMES:
                        key = DIAGNOSTIC_PREFIX + name
                        if key in outputs:
                            return_dict[key] = create_diagnostic_feature_tensormap(
                                standardize_featurizer_input_tensor(
                                    name, batch_data[name]
                                ),
                                batch_data["centers"],
                                batch_data["nef_to_edges_neighbor"],
                                sample_labels,
                                _diagnostic_pair_labels,
                            )

            # Hooks were registered before stage 1 (via prepare_diagnostic_handles) and
            # must remain active through stage 4 so that modules in
            # _calculate_last_layer_features and _calculate_atomic_predictions can also
            # be captured.
            _capture_diagnostics = _diagnostic_pair_labels is not None

            # ===== END DIAGNOSTIC-RELATED BLOCK

            node_features_list, edge_features_list = self.backend.calculate_features(
                batch_data,
                capture_diagnostics=_capture_diagnostics,
            )

            # If the long-range module is activated, we add the long-range features
            # on top of the node features

            if self.long_range:
                long_range_features = self._calculate_long_range_features(
                    systems,
                    node_features_list,
                    batch_data["edge_distances"],
                    batch_data["padding_mask"],
                )
                for i in range(self.num_readout_layers):
                    node_features_list[i] = (
                        node_features_list[i] + long_range_features
                    ) * 0.5**0.5

        # **Stages 3 & 4: Last Layer Features and Atomic Predictions**
        with torch.profiler.record_function("PET::predict"):
            requested_target_names: List[str] = []
            head_target_names: List[str] = []
            for name in self.target_names:
                if name in outputs:
                    requested_target_names.append(name)
                # diagnostic hooks may target any head, so keep them all in that case
                if _diagnostic_pair_labels is not None or (
                    should_compute_last_layer_features(name, outputs)
                ):
                    head_target_names.append(name)
            (
                atomic_predictions,
                node_last_layer_features_dict,
                edge_last_layer_features_dict,
            ) = self.backend.predict(
                node_features_list,
                edge_features_list,
                batch_data,
                cells,
                system_indices,
                requested_target_names,
                _per_edge_last_layers,
                head_target_names,
            )

        # **Stage 2: Intermediate Feature Output (Optional)**
        with torch.profiler.record_function("PET::_get_output_features"):
            if "feature" in outputs:
                features_dict = self._get_output_features(
                    node_features_list,
                    edge_features_list,
                    batch_data["cutoff_factors"],
                    selected_atoms,
                    sample_labels,
                    outputs,
                )
                # Since return_dict.update(features_dict) is not Torch-Scriptable,
                # we use a simple iteration over the features_dict items.
                for k, v in features_dict.items():
                    return_dict[k] = v

        # **Stage 3: Last Layer Feature Output (Optional)**
        with torch.profiler.record_function("PET::_get_output_last_layer_features"):
            last_layer_features_dict = self._get_output_last_layer_features(
                node_last_layer_features_dict,
                edge_last_layer_features_dict,
                batch_data["cutoff_factors"],
                selected_atoms,
                sample_labels,
                outputs,
            )

            for k, v in last_layer_features_dict.items():
                return_dict[k] = v

        # **Stage 4: Atomic Predictions**
        with torch.profiler.record_function("PET::_get_output_atomic_predictions"):
            atomic_predictions_dict = self._get_output_atomic_predictions(
                atomic_predictions,
                sample_labels,
                outputs,
                selected_atoms,
            )

            for k, v in atomic_predictions_dict.items():
                return_dict[k] = v

        # ===== BEGIN DIAGNOSTIC-RELATED BLOCK
        # All four computation stages are now complete.  Remove the diagnostic
        # hooks that were registered before stage 1.  Modules in additive_models,
        # scaler, and long_range_featurizer are excluded from diagnostic capture
        # (see EXCLUDED_MODULE_PREFIXES), so no hooks fire after this point.
        if (not torch.jit.is_scripting()) and (not torch.jit.is_tracing()):
            for h in _diagnostic_handles:
                h.remove()
        # ===== END DIAGNOSTIC-RELATED BLOCK

        return return_dict

    def _calculate_long_range_features(
        self,
        systems: List[System],
        node_features_list: List[torch.Tensor],
        edge_distances: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate long-range electrostatic features using Ewald summation.
        Forces use_ewald=True during training for stability.

        :param systems: List of `metatomic.torch.System` objects to process.
        :param node_features_list: List of node feature tensors from each GNN layer.
        :param edge_distances: Tensor of edge distances [n_atoms, max_num_neighbors].
        :param padding_mask: Boolean mask indicating real vs padded neighbors
            [n_atoms, max_num_neighbors].
        :return: Tensor of long-range features [n_atoms, d_pet].
        """
        if self.training:
            # Currently, the long-range implementation show instabilities
            # during training if P3MCalculator is used instead of the
            # EwaldCalculator. We will use the EwaldCalculator for training.
            self.long_range_featurizer.use_ewald = True
        flattened_lengths = edge_distances[padding_mask]
        short_range_features = (
            torch.stack(node_features_list).sum(dim=0)
            * (1 / len(node_features_list)) ** 0.5
        )
        long_range_features = self.long_range_featurizer(
            systems, short_range_features, flattened_lengths
        )
        return long_range_features

    def _get_cutoff_stats(
        self,
        atomic_cutoffs: torch.Tensor,
        padding_mask: torch.Tensor,
        sample_labels: Labels,
        selected_atoms: Optional[Labels],
        sample_kind: str,
    ) -> TensorMap:
        # padding_mask is True for real edges, False for padding, shape
        # (num_nodes, max_edges_per_node).
        num_neighbors = padding_mask.sum(dim=-1).to(atomic_cutoffs.dtype)
        values = torch.stack([atomic_cutoffs, num_neighbors], dim=-1)
        tmap = TensorMap(
            keys=self.single_label,
            blocks=[
                TensorBlock(
                    values=values,
                    samples=sample_labels,
                    components=[],
                    properties=Labels(
                        names=["property"],
                        values=torch.tensor([[0], [1]], device=values.device),
                        assume_unique=True,
                    ),
                )
            ],
        )
        if selected_atoms is not None:
            tmap = mts.slice(tmap, axis="samples", selection=selected_atoms)
        if sample_kind == "system":
            tmap = mts.mean_over_samples(tmap, sample_names=["atom"])
        return tmap

    def _get_output_features(
        self,
        node_features_list: List[torch.Tensor],
        edge_features_list: List[torch.Tensor],
        cutoff_factors: torch.Tensor,
        selected_atoms: Optional[Labels],
        sample_labels: Labels,
        requested_outputs: Dict[str, ModelOutput],
    ) -> Dict[str, TensorMap]:
        """
        Concatenate node and edge features from all layers into intermediate
        feature representations. Edge features are summed with cutoff weighting.

        :param node_features_list: List of node feature tensors from each GNN layer.
        :param edge_features_list: List of edge feature tensors from each GNN layer.
        :param cutoff_factors: Tensor of cutoff factors for edge distances
            [n_atoms, max_num_neighbors].
        :param selected_atoms: Optional Labels specifying a subset of atoms to include.
        :param sample_labels: Labels for all atoms in the batch [n_atoms, 2].
        :param requested_outputs: Dictionary of requested outputs.
        :return: Dictionary mapping "feature" to a TensorMap of intermediate
            representations, either per-atom or summed over atoms.
        """
        features_dict: Dict[str, TensorMap] = {}
        node_features = torch.cat(node_features_list, dim=1)
        edge_features = torch.cat(edge_features_list, dim=2)
        edge_features = (edge_features * cutoff_factors[:, :, None]).sum(dim=1)
        features = torch.cat([node_features, edge_features], dim=1)

        feature_tmap = TensorMap(
            keys=self.single_label,
            blocks=[
                TensorBlock(
                    values=features,
                    samples=sample_labels,
                    components=[],
                    properties=Labels(
                        names=["feature"],
                        values=torch.arange(
                            features.shape[-1], device=features.device
                        ).reshape(-1, 1),
                        assume_unique=True,
                    ),
                )
            ],
        )
        if selected_atoms is not None:
            feature_tmap = mts.slice(
                feature_tmap,
                axis="samples",
                selection=selected_atoms,
            )
        if requested_outputs["feature"].sample_kind == "atom":
            features_dict["feature"] = feature_tmap
        else:
            features_dict["feature"] = sum_over_atoms(feature_tmap)
        return features_dict

    def _get_output_last_layer_features(
        self,
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        cutoff_factors: torch.Tensor,
        selected_atoms: Optional[Labels],
        sample_labels: Labels,
        requested_outputs: Dict[str, ModelOutput],
    ) -> Dict[str, TensorMap]:
        """
        Combine node and edge last layer features for requested last layer
        features output. Edge features are summed with cutoff weighting.

        The features of all the heads of a target are concatenated, with properties
        labelled by the key of the block reading them with ``head_type="per_block"``.

        :param node_last_layer_features_dict: Dictionary mapping output names to
            lists of node last layer features.
        :param edge_last_layer_features_dict: Dictionary mapping output names to
            lists of edge last layer features.
        :param cutoff_factors: Tensor of cutoff factors for edge distances
            [n_atoms, max_num_neighbors].
        :param selected_atoms: Optional Labels specifying a subset of atoms to include.
        :param sample_labels: Labels for all atoms in the batch [n_atoms, 2].
        :param requested_outputs: Dictionary of requested outputs.
        :return: Dictionary mapping requested last layer features output names
            to TensorMaps of last layer features, either per-atom or summed over atoms.
        """
        last_layer_features_dict: Dict[str, List[torch.Tensor]] = {}
        last_layer_features_outputs: Dict[str, TensorMap] = {}
        for output_name in node_last_layer_features_dict.keys():
            if not should_compute_last_layer_features(output_name, requested_outputs):
                continue
            heads_per_readout_layer = self.backend.heads_per_readout_layer[output_name]
            # the features of each head, from all the readout layers
            features_by_head: List[List[torch.Tensor]] = []
            for _ in range(heads_per_readout_layer):
                features_by_head.append([])
            for i in range(len(node_last_layer_features_dict[output_name])):
                node_last_layer_features = node_last_layer_features_dict[output_name][i]
                edge_last_layer_features = edge_last_layer_features_dict[output_name][i]
                edge_last_layer_features = (
                    edge_last_layer_features * cutoff_factors[:, :, None]
                ).sum(dim=1)
                features_by_head[i % heads_per_readout_layer].append(
                    node_last_layer_features
                )
                features_by_head[i % heads_per_readout_layer].append(
                    edge_last_layer_features
                )
            last_layer_features_dict[output_name] = []
            for features in features_by_head:
                last_layer_features_dict[output_name].append(torch.cat(features, dim=1))

        for output_name in requested_outputs:
            if not (
                output_name.startswith("mtt::aux::")
                and output_name.endswith("_last_layer_features")
            ):
                continue
            base_name = output_name.replace("mtt::aux::", "").replace(
                "_last_layer_features", ""
            )
            # the corresponding output could be base_name or mtt::base_name
            if f"mtt::{base_name}" in last_layer_features_dict:
                base_name = f"mtt::{base_name}"
            last_layer_feature_tmap = TensorMap(
                keys=self.single_label,
                blocks=[
                    TensorBlock(
                        values=torch.cat(last_layer_features_dict[base_name], dim=1),
                        samples=sample_labels,
                        components=[],
                        properties=self.last_layer_features_properties[base_name],
                    )
                ],
            )
            if selected_atoms is not None:
                last_layer_feature_tmap = mts.slice(
                    last_layer_feature_tmap,
                    axis="samples",
                    selection=selected_atoms,
                )
            last_layer_features_options = requested_outputs[output_name]
            if last_layer_features_options.sample_kind == "atom":
                last_layer_features_outputs[output_name] = last_layer_feature_tmap
            else:
                last_layer_features_outputs[output_name] = sum_over_atoms(
                    last_layer_feature_tmap
                )
        return last_layer_features_outputs

    def _get_output_atomic_predictions(
        self,
        atomic_predictions: Dict[str, List[torch.Tensor]],
        sample_labels: Labels,
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        """
        Wrap the per-block atomic predictions computed by the backend into TensorMaps.
        Returns per-atom or per-structure predictions based on output configuration.

        :param atomic_predictions: Dictionary mapping output names to lists of per-block
            flat prediction tensors, as returned by :meth:`PETBackend.predict` (the node
            and edge contributions are already summed and rank-2 Cartesian tensors are
            already symmetrized).
        :param sample_labels: Labels for all atoms in the batch [n_atoms, 2].
        :param outputs: Dictionary of requested outputs.
        :param selected_atoms: Optional Labels specifying a subset of atoms to include.
        :return: Dictionary mapping requested output names to TensorMaps of
            predictions, either per-atom or summed over atoms.
        """
        atomic_predictions_tmap_dict: Dict[str, TensorMap] = {}
        for output_name in self.target_names:
            if output_name in outputs:
                prediction_blocks = atomic_predictions[output_name]
                blocks: List[TensorBlock] = []
                block_index = 0
                for shape, components, properties in zip(
                    self.output_shapes[output_name].values(),
                    self.component_labels[output_name],
                    self.property_labels[output_name],
                    strict=True,
                ):
                    blocks.append(
                        TensorBlock(
                            values=prediction_blocks[block_index].reshape([-1] + shape),
                            samples=sample_labels,
                            components=components,
                            properties=properties,
                        )
                    )
                    block_index += 1
                atomic_predictions_tmap_dict[output_name] = TensorMap(
                    keys=self.key_labels[output_name],
                    blocks=blocks,
                )
        # If selected atoms request is provided, we slice the atomic predictions
        # tensor maps to get the predictions for the selected atoms only.

        if selected_atoms is not None:
            for output_name, tmap in atomic_predictions_tmap_dict.items():
                atomic_predictions_tmap_dict[output_name] = mts.slice(
                    tmap, axis="samples", selection=selected_atoms
                )

        # If per-atom predictions are requested, we return the atomic predictions
        # tensor maps. Otherwise, we sum the atomic predictions over the atoms
        # to get the final per-structure predictions for each requested output.

        for output_name, atomic_property in atomic_predictions_tmap_dict.items():
            if outputs[output_name].sample_kind == "atom":
                atomic_predictions_tmap_dict[output_name] = atomic_property
            else:
                atomic_predictions_tmap_dict[output_name] = sum_over_atoms(
                    atomic_property
                )

        return atomic_predictions_tmap_dict

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint: Dict[str, Any],
        context: Literal["restart", "finetune", "export"],
    ) -> "PET":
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

        finetune_config = model_state_dict.pop("finetune_config", {})
        if finetune_config:
            # Re-apply the finetuning strategy to restore the trainable/frozen
            # parameter state (and LoRA layers, if any). ``inherit_heads`` is
            # skipped here: it is a one-time weight-copy initialization step that
            # already ran when finetuning first started, and by now its source
            # target may have been pruned as stale.
            model = apply_finetuning_strategy(
                model, finetune_config, apply_inherit_heads=False
            )
        state_dict_iter = iter(model_state_dict.keys())
        while True:
            key = next(state_dict_iter)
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
            raise ValueError(f"unsupported dtype {dtype} for PET")

        # Make sure the model is all in the same dtype
        # For example, after training, the additive models could still be in
        # float64
        self.to(dtype)

        if self.long_range:
            interaction_range = torch.inf
        else:
            # feedforward also combines reversed messages after the last layer
            num_message_passing_steps = self.num_gnn_layers
            if self.featurizer_type == "feedforward":
                num_message_passing_steps += 1
            interaction_range = num_message_passing_steps * self.cutoff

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

    def _add_output(self, target_name: str, target_info: TargetInfo) -> None:
        """
        Register a new output target by creating corresponding heads and last layers.
        Sets up node/edge heads and linear layers for all readout layers.

        :param target_name: Name of the target to add.
        :param target_info: TargetInfo object containing details about the target.
        """
        # one output shape for each tensor block, grouped by target (i.e. tensormap)
        self.output_shapes[target_name] = {}
        for key, block in target_info.layout.items():
            dict_key = target_name
            for n, k in zip(key.names, key.values, strict=True):
                dict_key += f"_{n}_{int(k)}"
            self.output_shapes[target_name][dict_key] = [
                len(comp.values) for comp in block.components
            ] + [len(block.properties.values)]

        self.outputs[target_name] = target_info

        # The learnable heads and last layers live on the pure-PyTorch backend.
        self.backend.add_output(target_name, self.output_shapes[target_name])

        num_last_layer_features = self.num_readout_layers * (
            self.backend.d_head_node + self.backend.d_head_edge
        )
        num_heads = self.backend.heads_per_readout_layer[target_name]
        ll_features_info = get_features_info(
            num_heads * num_last_layer_features,
            description=f"last layer features for {target_name}",
        )
        if num_heads > 1:
            # the features of the heads of each block, labelled by its key
            keys = target_info.layout.keys
            features = torch.arange(num_last_layer_features, dtype=torch.int32)
            properties = Labels(
                keys.names + ["feature"],
                torch.cat(
                    [
                        keys.values.repeat_interleave(num_last_layer_features, dim=0),
                        features.repeat(len(keys)).unsqueeze(1),
                    ],
                    dim=1,
                ),
            )
            block = ll_features_info.layout.block()
            ll_features_info = TargetInfo(
                TensorMap(
                    Labels.single(),
                    [TensorBlock(block.values, block.samples, [], properties)],
                ),
                description=ll_features_info.description,
            )
        if self.backend.conditioned_last_layers[target_name]:
            ll_features_info.layout.set_info("last_layer_per_atomic_type", "true")
        self.last_layer_features_properties[target_name] = (
            ll_features_info.layout.block().properties
        )
        self.outputs[get_last_layer_features_name(target_name)] = ll_features_info
        self.key_labels[target_name] = target_info.layout.keys
        self.component_labels[target_name] = [
            block.components for block in target_info.layout.blocks()
        ]
        self.property_labels[target_name] = [
            block.properties for block in target_info.layout.blocks()
        ]

    def remove_output(self, target_name: str) -> None:
        """
        Remove a previously registered output target, mirroring ``_add_output``.

        Used to drop targets whose heads are no longer meaningful after a
        backbone-altering fine-tuning run (``full``/``lora``).

        :param target_name: Name of the target to remove.
        """
        self.output_shapes.pop(target_name, None)
        self.outputs.pop(target_name, None)
        self.outputs.pop(get_last_layer_features_name(target_name), None)
        self.backend.remove_output(target_name)
        self.key_labels.pop(target_name, None)
        self.last_layer_features_properties.pop(target_name, None)
        self.component_labels.pop(target_name, None)
        self.property_labels.pop(target_name, None)
        self.target_names.remove(target_name)
        self.dataset_info.targets.pop(target_name, None)

    @classmethod
    def upgrade_checkpoint(
        cls, checkpoint: Dict, version: Optional[int] = None
    ) -> Dict:
        return common_upgrade_checkpoint(
            checkpoint, version, cls.__checkpoint_version__, "model", checkpoints
        )

    def get_checkpoint(
        self, best_model_state_dict: Optional[dict[str, Any]] = None
    ) -> Dict:
        model_state_dict = self.state_dict()
        model_state_dict["finetune_config"] = self.finetune_config

        if best_model_state_dict is None:
            best_model_state_dict = model_state_dict
        else:
            best_model_state_dict["finetune_config"] = self.finetune_config

        checkpoint = {
            "architecture_name": "pet",
            "model_ckpt_version": self.__checkpoint_version__,
            "metadata": self.metadata,
            "model_data": {
                "model_hypers": self.hypers,
                "dataset_info": self.dataset_info,
            },
            "epoch": None,
            "best_epoch": None,
            "model_state_dict": model_state_dict,
            "best_model_state_dict": best_model_state_dict,
        }
        return checkpoint


def _extract_charge_spin_multiplicity(
    systems: List[System], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pull per-system ``charge`` and ``spin_multiplicity`` off each ``System``.

    Systems without the keys fall back to charge=0 / spin_multiplicity=1. Values
    are validated to be integer-valued before the long() cast and a clear error
    is raised otherwise.

    :param systems: list of systems to extract charge/spin_multiplicity from.
    :param device: device on which to allocate the returned tensors.
    :return: ``(charges, spin_multiplicities)`` tensors of shape ``[n_systems]``,
        ``dtype=torch.long``.
    """
    n_systems = len(systems)
    charges = torch.zeros(n_systems, dtype=torch.long, device=device)
    spin_multiplicities = torch.ones(n_systems, dtype=torch.long, device=device)
    for i, system in enumerate(systems):
        if "charge" in system.known_data():
            raw_charge = system.get_data("charge").block().values
            if not torch.equal(raw_charge.round(), raw_charge):
                raise ValueError(
                    "charge must be an integer value, got "
                    + str(raw_charge.item())
                    + " for system "
                    + str(i)
                )
            charges[i] = raw_charge.long().squeeze()
        if "spin_multiplicity" in system.known_data():
            raw_spin_multiplicity = system.get_data("spin_multiplicity").block().values
            if not torch.equal(raw_spin_multiplicity.round(), raw_spin_multiplicity):
                raise ValueError(
                    "spin_multiplicity must be an integer value, got "
                    + str(raw_spin_multiplicity.item())
                    + " for system "
                    + str(i)
                )
            spin_multiplicities[i] = raw_spin_multiplicity.long().squeeze()
    return charges, spin_multiplicities


def get_last_layer_features_name(target_name: str) -> str:
    """
    Get the auxiliary output name for last layer features of a target.

    :param target_name: Name of the target.
    :return: Name of the corresponding last layer features output.
    """
    base_name = target_name.replace("mtt::", "")
    return f"mtt::aux::{base_name}_last_layer_features"


def should_compute_last_layer_features(
    output_name: str, requested_outputs: Dict[str, ModelOutput]
) -> bool:
    """
    Check if last layer features should be computed for an output.

    :param output_name: Name of the output to check.
    :param requested_outputs: Dictionary of requested outputs.
    :return: True if last layer features should be computed, False otherwise.
    """
    if output_name in requested_outputs:
        return True
    ll_features_name = get_last_layer_features_name(
        output_name.replace("mtt::aux::", "")
    )
    return ll_features_name in requested_outputs
