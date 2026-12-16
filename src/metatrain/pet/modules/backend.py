from collections.abc import Mapping
from math import prod
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..documentation import ModelHypers
from .adaptive_cutoff import sample_num_neighbors_adaptive
from .conditioning import SystemConditioningEmbedding
from .readout import LinearReadout
from .structures import compute_batch_tensors
from .transformer import CartesianTransformer


#: Hypers set either globally or per target, with the value for targets absent from a
#: per-target dict.
PER_TARGET_HYPERS = {"head_type": "per_target", "readout_type": None}


def resolve_per_target(hyper: Any, target_name: str, default: Any) -> Any:
    """Resolve a hyperparameter that is set either globally or per target.

    :param hyper: The hyperparameter value, either global or keyed by target name.
    :param target_name: Name of the target to resolve the hyperparameter for.
    :param default: Value to use for targets absent from a per-target dict.
    :return: The value of the hyperparameter for this target.
    """
    if isinstance(hyper, Mapping):
        return hyper.get(target_name, default)
    return hyper


class PETBackend(torch.nn.Module):
    """
    Pure-PyTorch backend of the PET architecture.

    This module contains the structure-preprocessing, featurization and prediction
    steps of PET, operating purely on plain :class:`torch.Tensor` objects. It does not
    touch any metatensor / metatomic objects (``System``, ``Labels``, ``TensorMap``),
    so that it can be ``torch.compile``-d. The surrounding
    :class:`metatrain.pet.model.PET` module is responsible for extracting the input
    tensors from a list of ``System`` objects and for wrapping the returned predictions
    back into ``TensorMap`` objects.

    The learnable submodules of PET (GNN layers, embedders, heads, last layers, ...)
    are *owned* by this module. The per-output heads and last layers are populated
    lazily by :meth:`metatrain.pet.model.PET._add_output`.

    :param hypers: Hyperparameters for the PET model. See the documentation for details.
    :param atomic_types: Sorted list of atomic types the model supports.
    """

    NUM_FEATURE_TYPES: int = 2  # node + edge features

    def __init__(self, hypers: ModelHypers, atomic_types: List[int]) -> None:
        super().__init__()

        # Cache frequently accessed hyperparameters
        self.nl_is_strict = bool(hypers["long_range"]["enable"])
        self.cutoff = float(hypers["cutoff"])
        self.cutoff_function = hypers["cutoff_function"]
        self.cutoff_width = float(hypers["cutoff_width"])
        # Targets of the adaptive cutoff (disabled until set): ``PET`` checks and sets
        # them with ``set_num_neighbors_adaptive`` right after creating the backend.
        self.num_neighbors_adaptive: Optional[float] = None
        # ``[low, high]`` range of ``variable_num_neighbors_adaptive``, if set
        self.variable_num_neighbors: Optional[List[int]] = None
        # Whether to sample the target number of neighbors of each structure from the
        # ``variable_num_neighbors_adaptive`` range. The trainer enables it for the
        # training batches only; otherwise ``num_neighbors_adaptive`` is used.
        self.sample_num_neighbors: bool = False
        self.adaptive_cutoff_method = hypers["adaptive_cutoff_method"]
        self.cutoff_width_adaptive = float(hypers["cutoff_width_adaptive"])
        self.d_pet = hypers["d_pet"]
        self.d_node = hypers["d_node"]
        d_head = hypers["d_head"]
        if isinstance(d_head, dict):
            self.d_head_node = d_head["node"]
            self.d_head_edge = d_head["edge"]
        else:
            self.d_head_node = d_head
            self.d_head_edge = d_head
        self.head_type = hypers["head_type"]
        self.num_head_layers = hypers["num_head_layers"]
        if self.num_head_layers < 1:
            raise ValueError(
                f"num_head_layers must be >= 1, got {self.num_head_layers}"
            )
        self.readout_type = hypers["readout_type"]
        self.d_feedforward = hypers["d_feedforward"]
        self.num_heads = hypers["num_heads"]
        self.num_gnn_layers = hypers["num_gnn_layers"]
        self.num_attention_layers = hypers["num_attention_layers"]
        self.normalization = hypers["normalization"]
        self.activation = hypers["activation"]
        self.attention_temperature = hypers["attention_temperature"]
        self.smooth_attention_cutoff = hypers["smooth_attention_cutoff"]
        self.transformer_type = hypers["transformer_type"]
        self.featurizer_type = hypers["featurizer_type"]

        num_atomic_species = len(atomic_types)

        # ``species_to_species_index`` is registered first so that it remains the first
        # entry of the ``state_dict`` (an integer buffer), which the checkpoint dtype
        # probe in ``PET.load_checkpoint`` relies on.
        self.register_buffer(
            "species_to_species_index",
            torch.full((max(atomic_types) + 1,), -1),
        )
        for i, species in enumerate(atomic_types):
            self.species_to_species_index[species] = i

        self.gnn_layers = torch.nn.ModuleList(
            [
                CartesianTransformer(
                    self.cutoff,
                    self.cutoff_width,
                    self.d_pet,
                    self.num_heads,
                    self.d_node,
                    self.d_feedforward,
                    self.num_attention_layers,
                    self.normalization,
                    self.activation,
                    self.attention_temperature,
                    self.transformer_type,
                    num_atomic_species,
                    layer_index == 0,  # is first layer
                    self.smooth_attention_cutoff,
                )
                for layer_index in range(self.num_gnn_layers)
            ]
        )
        if self.featurizer_type == "feedforward":
            self.num_readout_layers = 1
            self.combination_norms = torch.nn.ModuleList(
                [torch.nn.LayerNorm(2 * self.d_pet) for _ in range(self.num_gnn_layers)]
            )
            self.combination_mlps = torch.nn.ModuleList(
                [
                    torch.nn.Sequential(
                        torch.nn.Linear(2 * self.d_pet, 2 * self.d_pet),
                        torch.nn.SiLU(),
                        torch.nn.Linear(2 * self.d_pet, self.d_pet),
                    )
                    for _ in range(self.num_gnn_layers)
                ]
            )
        else:
            self.num_readout_layers = self.num_gnn_layers
            self.combination_norms = torch.nn.ModuleList()
            self.combination_mlps = torch.nn.ModuleList()

        self.node_embedders = torch.nn.ModuleList(
            [
                torch.nn.Embedding(num_atomic_species, self.d_node)
                for _ in range(self.num_readout_layers)
            ]
        )
        self.edge_embedder = torch.nn.Embedding(num_atomic_species, self.d_pet)

        if hypers["system_conditioning"]:
            self.system_conditioning: Optional[SystemConditioningEmbedding] = (
                SystemConditioningEmbedding(
                    d_out=self.d_node,
                    max_charge=hypers["max_charge"],
                    max_spin_multiplicity=hypers["max_spin_multiplicity"],
                )
            )
        else:
            self.system_conditioning = None

        # Per-output heads and last layers, populated by ``PET._add_output``.
        self.node_heads = torch.nn.ModuleDict()
        self.edge_heads = torch.nn.ModuleDict()
        self.node_last_layers = torch.nn.ModuleDict()
        self.edge_last_layers = torch.nn.ModuleDict()
        # Number of heads per readout layer for each output: 1 for
        # ``head_type="per_target"``, the number of blocks for ``"per_block"``.
        self.heads_per_readout_layer: Dict[str, int] = {}
        # Whether the edge last layers of each output are applied to the edge features
        # pooled over neighbors
        self.pool_edges: Dict[str, bool] = {}
        # Whether the last layers of each output are conditioned on the atomic type
        self.conditioned_last_layers: Dict[str, bool] = {}

        # ===== BEGIN DIAGNOSTIC-RELATED ATTRIBUTES
        # These are used to capture the node and edge features from each GNN layer post
        # message passing, for diagnostic purposes.
        self.gnn_layers_post_mp_node = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(self.num_gnn_layers)]
        )
        self.gnn_layers_post_mp_edge = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(self.num_gnn_layers)]
        )
        # These are used to capture the raw backbone features before they are processed
        # by the featurizer heads, for diagnostic purposes.
        self.node_backbone = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(self.num_readout_layers)]
        )
        self.edge_backbone = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(self.num_readout_layers)]
        )
        # ===== END DIAGNOSTIC-RELATED ATTRIBUTES

    def add_output(self, target_name: str, output_shapes: Dict[str, List[int]]) -> None:
        """
        Create the node/edge heads and last layers for a new output target.

        This is the pure-PyTorch part of registering an output: it builds the learnable
        modules from the plain per-block output shapes. The metatensor-side bookkeeping
        (``ModelOutput``, key / component / property labels) stays on
        :class:`metatrain.pet.model.PET`.

        :param target_name: Name of the target to add.
        :param output_shapes: Mapping from per-block key to the block's shape (the
            component sizes followed by the number of properties), as computed by
            :meth:`metatrain.pet.model.PET._add_output`.
        """
        head_type = resolve_per_target(
            self.head_type, target_name, PER_TARGET_HYPERS["head_type"]
        )
        readout_type = resolve_per_target(
            self.readout_type, target_name, PER_TARGET_HYPERS["readout_type"]
        )

        heads_per_readout_layer = len(output_shapes) if head_type == "per_block" else 1
        self.heads_per_readout_layer[target_name] = heads_per_readout_layer
        self.pool_edges[target_name] = (
            head_type == "per_block" or readout_type == "one-hot"
        )
        self.node_heads[target_name] = self._make_heads(
            self.d_node, self.d_head_node, heads_per_readout_layer
        )
        self.edge_heads[target_name] = self._make_heads(
            self.d_pet, self.d_head_edge, heads_per_readout_layer
        )

        self.conditioned_last_layers[target_name] = readout_type == "one-hot"
        n_groups: Optional[int] = None
        if readout_type == "one-hot":
            n_groups = self.edge_embedder.num_embeddings

        self.node_last_layers[target_name] = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        key: LinearReadout(
                            self.d_head_node, prod(shape), n_groups, bias=True
                        )
                        for key, shape in output_shapes.items()
                    }
                )
                for _ in range(self.num_readout_layers)
            ]
        )

        self.edge_last_layers[target_name] = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        key: LinearReadout(
                            self.d_head_edge, prod(shape), n_groups, bias=True
                        )
                        for key, shape in output_shapes.items()
                    }
                )
                for _ in range(self.num_readout_layers)
            ]
        )

    def _set_num_neighbors_adaptive(
        self,
        num_neighbors_adaptive: Optional[int],
        variable_num_neighbors_adaptive: Optional[List[int]] = None,
    ) -> None:
        """Set the target numbers of neighbors of the adaptive cutoff.

        The values are checked by :meth:`PET.set_num_neighbors_adaptive`.

        :param num_neighbors_adaptive: ``None`` to disable the adaptive cutoff, or the
            target number of neighbors used outside of training (and during training
            when no range is set).
        :param variable_num_neighbors_adaptive: ``None``, or a ``[low, high]`` range
            from which the target is sampled with :func:`sample_num_neighbors_adaptive`
            when ``sample_num_neighbors`` is set.
        """
        self.num_neighbors_adaptive = (
            None if num_neighbors_adaptive is None else float(num_neighbors_adaptive)
        )
        if variable_num_neighbors_adaptive is None:
            self.variable_num_neighbors = None
        else:
            self.variable_num_neighbors = [
                int(variable_num_neighbors_adaptive[0]),
                int(variable_num_neighbors_adaptive[1]),
            ]

    def _make_heads(
        self, d_in: int, d_out: int, heads_per_readout_layer: int
    ) -> torch.nn.ModuleList:
        """
        Build the heads of one target, for all readout layers.

        Each head is made of ``num_head_layers`` Linear+SiLU layers, mapping
        ``d_in`` to ``d_out`` and then ``d_out`` to ``d_out``.

        :param d_in: Input dimension of the heads.
        :param d_out: Output dimension of the heads.
        :param heads_per_readout_layer: Number of heads per readout layer.
        :return: A flat list of ``num_readout_layers * heads_per_readout_layer``
            heads, where head ``j`` of readout layer ``i`` is at index
            ``i * heads_per_readout_layer + j``. Block ``j`` of a target reads head
            ``j % heads_per_readout_layer``, i.e. its own head with
            ``head_type="per_block"`` and the shared head otherwise.
        """
        heads: List[torch.nn.Module] = []
        for _ in range(self.num_readout_layers * heads_per_readout_layer):
            layers: List[torch.nn.Module] = [
                torch.nn.Linear(d_in, d_out),
                torch.nn.SiLU(),
            ]
            for _ in range(self.num_head_layers - 1):
                layers += [torch.nn.Linear(d_out, d_out), torch.nn.SiLU()]
            heads.append(torch.nn.Sequential(*layers))
        return torch.nn.ModuleList(heads)

    def remove_output(self, target_name: str) -> None:
        """
        Remove the node/edge heads and last layers for a previously registered output
        target, mirroring :meth:`add_output`.

        ``torch.nn.ModuleDict.pop`` has no ``default`` argument, so presence is
        checked explicitly before deleting.

        :param target_name: Name of the target to remove.
        """
        if target_name in self.node_heads:
            del self.node_heads[target_name]
        if target_name in self.edge_heads:
            del self.edge_heads[target_name]
        if target_name in self.node_last_layers:
            del self.node_last_layers[target_name]
        if target_name in self.edge_last_layers:
            del self.edge_last_layers[target_name]
        self.heads_per_readout_layer.pop(target_name, None)
        self.pool_edges.pop(target_name, None)
        self.conditioned_last_layers.pop(target_name, None)

    def preprocess(
        self,
        positions: torch.Tensor,
        centers: torch.Tensor,
        neighbors: torch.Tensor,
        species: torch.Tensor,
        cell_contributions: torch.Tensor,
        cell_shifts: torch.Tensor,
        system_indices: Optional[torch.Tensor] = None,
        num_systems: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """
        Run structure preprocessing on plain tensors.

        This computes edge vectors, optional adaptive cutoffs, cutoff factors and the
        NEF reshaping, returning the per-edge batch tensors consumed by
        :meth:`compute_features` and the wrapping logic in :class:`PET`. It is kept
        separate from :meth:`compute_features` so that diagnostic hooks (which need the
        post-cutoff ``centers`` / ``nef_to_edges_neighbor``) can be registered in
        between.

        :param positions: Concatenated atomic positions, shape ``(num_nodes, 3)``.
        :param centers: Flat center atom global indices, shape ``(n_edges,)``.
        :param neighbors: Flat neighbor atom global indices, shape ``(n_edges,)``.
        :param species: Concatenated atomic species, shape ``(num_nodes,)``.
        :param cell_contributions: Contributions of the cell shifts to the edge
            vectors, shape ``(n_edges, 3)``.
        :param cell_shifts: Integer cell shift vectors, shape ``(n_edges, 3)``.
        :param system_indices: Index of the structure of each atom, shape
            ``(num_nodes,)``. When ``sample_num_neighbors`` is set, with
            ``variable_num_neighbors_adaptive`` given, a target number of neighbors
            is sampled for each structure.
            If ``None``, all atoms are treated as a single structure.
        :param num_systems: Number of structures in the batch. Only used together
            with ``system_indices``.
        :return: A dictionary ``batch_data`` of the intermediate tensors:
            - `element_indices_nodes`: The atomic species of the central atoms
            - `element_indices_neighbors`: The atomic species of the neighboring atoms
            - `edge_vectors`: The cartesian edge vectors between the central atoms and
                their neighbors
            - `edge_distances`: The distances between the central atoms and their
                neighbors
            - `padding_mask`: A padding mask indicating which neighbors are real, and
                which are padded
            - `reverse_neighbor_index`: The reversed neighbor list for each central atom
            - `cutoff_factors`: The cutoff function values for each edge
            - `atomic_cutoffs_stats`: Diagnostic per-atom cutoff radius (detached
                from the autograd graph). With adaptive cutoff active this is
                the per-atom adapted cutoff; otherwise every entry equals
                ``cutoff``. Always shape ``(num_nodes,)``.
            - `centers`: Flat tensor of center atom global indices for each real
            (non-padded) edge, shape ``(n_edges,)``. Suitable for use with
            :func:`get_pair_sample_labels`.
            - `neighbors`: Flat tensor of neighbor atom global indices for each real
            (non-padded) edge, shape ``(n_edges,)``. Suitable for use with
            :func:`get_pair_sample_labels`.
            - `nef_to_edges_neighbor`: Index tensor of shape ``(n_edges,)`` such that
            `nef_tensor[centers, nef_to_edges_neighbor]` recovers the flat edge array
            from a NEF-format tensor. Needed to flatten 3D (edge-like) hook outputs back
            to per-edge arrays for TensorMap construction.
            - `cell_shifts`: Integer cell shift vectors for each real (non-padded) edge,
            shape ``(n_edges, 3)``. Columns correspond to ``(cell_shift_a, cell_shift_b,
            cell_shift_c)``. Suitable for use with :func:`get_pair_sample_labels`.
        """
        # per-atom target number of neighbors of the adaptive cutoff
        num_neighbors_adaptive: Optional[torch.Tensor] = None
        fixed_num_neighbors_adaptive = self.num_neighbors_adaptive
        if fixed_num_neighbors_adaptive is not None:
            num_nodes = positions.shape[0]
            # local copy, for TorchScript to refine the Optional type
            variable_num_neighbors = self.variable_num_neighbors
            if self.sample_num_neighbors and variable_num_neighbors is not None:
                # one target per structure, shared by all its atoms
                if system_indices is None:
                    num_neighbors_adaptive = sample_num_neighbors_adaptive(
                        variable_num_neighbors[0],
                        variable_num_neighbors[1],
                        1,
                        positions.device,
                        positions.dtype,
                    ).expand(num_nodes)
                else:
                    num_neighbors_adaptive = sample_num_neighbors_adaptive(
                        variable_num_neighbors[0],
                        variable_num_neighbors[1],
                        num_systems,
                        positions.device,
                        positions.dtype,
                    )[system_indices]
            else:
                num_neighbors_adaptive = torch.full(
                    (num_nodes,),
                    fixed_num_neighbors_adaptive,
                    device=positions.device,
                    dtype=positions.dtype,
                )

        (
            element_indices_nodes,
            element_indices_neighbors,
            edge_vectors,
            edge_distances,
            padding_mask,
            reverse_neighbor_index,
            cutoff_factors,
            atomic_cutoffs_stats,
            centers,
            neighbors,
            nef_to_edges_neighbor,
            cell_shifts,
        ) = compute_batch_tensors(
            positions,
            centers,
            neighbors,
            species,
            cell_contributions,
            cell_shifts,
            self.species_to_species_index,
            self.cutoff,
            self.cutoff_function,
            self.cutoff_width,
            num_neighbors_adaptive,
            self.adaptive_cutoff_method,
            self.cutoff_width_adaptive,
            self.nl_is_strict,
        )

        batch_data: Dict[str, torch.Tensor] = {
            "element_indices_nodes": element_indices_nodes,
            "element_indices_neighbors": element_indices_neighbors,
            "edge_vectors": edge_vectors,
            "edge_distances": edge_distances,
            "padding_mask": padding_mask,
            "reverse_neighbor_index": reverse_neighbor_index,
            "cutoff_factors": cutoff_factors,
            "atomic_cutoffs_stats": atomic_cutoffs_stats,
            "centers": centers,
            "neighbors": neighbors,
            "nef_to_edges_neighbor": nef_to_edges_neighbor,
            "cell_shifts": cell_shifts,
        }
        return batch_data

    def calculate_features(
        self,
        batch_data: Dict[str, torch.Tensor],
        capture_diagnostics: bool = False,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Calculate node and edge features using the selected featurization strategy.
        Returns lists of feature tensors from GNN layers.

        :param batch_data: Dictionary containing input tensors required for feature
            computation
        :param capture_diagnostics: Whether to capture diagnostic features via temporary
            module hooks. This is only used when diagnostic outputs are requested, and
            it is skipped in TorchScript / tracing mode where hooks are not supported.
        :return: Tuple of two lists:
            - List of node feature tensors
            - List of edge feature tensors
            In the case of feedforward featurization, each list contains a single tensor
            from the final GNN layer. In the case of residual featurization, each list
            contains tensors from all GNN layers.
        """

        featurizer_inputs: Dict[str, torch.Tensor] = {
            "element_indices_nodes": batch_data["element_indices_nodes"],
            "element_indices_neighbors": batch_data["element_indices_neighbors"],
            "edge_vectors": batch_data["edge_vectors"],
            "edge_distances": batch_data["edge_distances"],
            "reverse_neighbor_index": batch_data["reverse_neighbor_index"],
            "padding_mask": batch_data["padding_mask"],
            "cutoff_factors": batch_data["cutoff_factors"],
        }
        if self.system_conditioning is not None:
            featurizer_inputs["charge"] = batch_data["charge"]
            featurizer_inputs["spin_multiplicity"] = batch_data["spin_multiplicity"]
            featurizer_inputs["system_indices"] = batch_data["system_indices"]

        # the scaled_dot_product_attention function from torch cannot do
        # double backward, so we will use manual attention if needed
        use_manual_attention = (
            batch_data["edge_vectors"].requires_grad and self.training
        )

        if self.featurizer_type == "feedforward":
            node_features_list, edge_features_list = (
                self._feedforward_featurization_impl(
                    featurizer_inputs, use_manual_attention
                )
            )
        else:
            node_features_list, edge_features_list = self._residual_featurization_impl(
                featurizer_inputs, use_manual_attention
            )

        # ===== BEGIN DIAGNOSTIC-RELATED BLOCK
        # Pass the raw node and edge backbone features through identity modules so
        # that diagnostic hooks on ``node_backbone[i]`` / ``edge_backbone[i]`` fire.
        # Skipped when no diagnostic output was requested, and always skipped in
        # TorchScript / tracing mode where hooks are never registered.
        if (
            capture_diagnostics
            and (not torch.jit.is_scripting())
            and (not torch.jit.is_tracing())
        ):
            new_node_features: List[torch.Tensor] = []
            for i in range(len(node_features_list)):
                new_node_features.append(self.node_backbone[i](node_features_list[i]))
            node_features_list = new_node_features

            new_edge_features: List[torch.Tensor] = []
            for i in range(len(edge_features_list)):
                new_edge_features.append(self.edge_backbone[i](edge_features_list[i]))
            edge_features_list = new_edge_features
        # ===== END DIAGNOSTIC-RELATED BLOCK

        return node_features_list, edge_features_list

    def predict(
        self,
        node_features_list: List[torch.Tensor],
        edge_features_list: List[torch.Tensor],
        batch_data: Dict[str, torch.Tensor],
        cells: torch.Tensor,
        system_indices: torch.Tensor,
        requested_output_names: List[str],
        per_edge_last_layers: bool = False,
        head_output_names: Optional[List[str]] = None,
    ) -> Tuple[
        Dict[str, List[torch.Tensor]],
        Dict[str, List[torch.Tensor]],
        Dict[str, List[torch.Tensor]],
    ]:
        """
        Compute the per-block atomic predictions and last-layer features.

        :param node_features_list: Per-layer node features (possibly modified by the
            long-range featurizer).
        :param edge_features_list: Per-layer edge features.
        :param batch_data: Dictionary containing input tensors required for feature
            calculation.
        :param cells: Stacked cell tensors, shape ``(num_systems, 3, 3)``, used to
            normalize non-conservative stress predictions by cell volume.
        :param system_indices: System index for each atom, shape ``(num_nodes,)``.
        :param requested_output_names: Names of the target outputs to compute.
        :param per_edge_last_layers: Whether to apply all the edge last layers to each
            edge before pooling over neighbors.
        :param head_output_names: Names of additional targets whose heads are
            evaluated, on top of ``requested_output_names``.
        :return: A tuple ``(atomic_predictions, node_ll_features, edge_ll_features)``
            where ``atomic_predictions`` maps each requested output to a list of
            per-block flat prediction tensors, and the last-layer feature dictionaries
            map each output to its per-layer node / edge last-layer features.
        """
        padding_mask = batch_data["padding_mask"]
        cutoff_factors = batch_data["cutoff_factors"]
        element_indices_nodes = batch_data["element_indices_nodes"]
        present_types: Optional[torch.Tensor] = None
        if any(self.conditioned_last_layers.values()):
            present_types = torch.unique(element_indices_nodes)

        evaluated_heads = list(requested_output_names)
        if head_output_names is not None:
            for name in head_output_names:
                if name not in evaluated_heads:
                    evaluated_heads.append(name)

        node_ll_features, edge_ll_features = self._calculate_last_layer_features(
            node_features_list,
            edge_features_list,
            evaluated_heads,
        )

        node_atomic_predictions_dict, edge_atomic_predictions_dict = (
            self._calculate_atomic_predictions(
                node_ll_features,
                edge_ll_features,
                padding_mask,
                cutoff_factors,
                requested_output_names,
                element_indices_nodes,
                present_types,
                per_edge_last_layers,
            )
        )

        # Sum the node and edge contributions over all GNN layers, block by block.
        atomic_predictions: Dict[str, List[torch.Tensor]] = {}
        for output_name in node_atomic_predictions_dict.keys():
            node_by_layer = node_atomic_predictions_dict[output_name]
            edge_by_layer = edge_atomic_predictions_dict[output_name]
            num_blocks = len(node_by_layer[0])
            block_sums: List[torch.Tensor] = []
            for b in range(num_blocks):
                block_sum = node_by_layer[0][b] + edge_by_layer[0][b]
                for layer in range(1, len(node_by_layer)):
                    block_sum = (
                        block_sum + node_by_layer[layer][b] + edge_by_layer[layer][b]
                    )
                block_sums.append(block_sum)

            if output_name.split("/")[0] == "non_conservative_stress":
                num_properties = block_sums[0].shape[1] // 9
                block_sums[0] = process_non_conservative_stress(
                    block_sums[0],
                    cells,
                    system_indices,
                    num_properties,
                )

            atomic_predictions[output_name] = block_sums

        return atomic_predictions, node_ll_features, edge_ll_features

    def _feedforward_featurization_impl(
        self, inputs: Dict[str, torch.Tensor], use_manual_attention: bool
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Feedforward featurization: iterates features through all GNN layers,
        returning only the final layer outputs. Uses combination MLPs to mix
        forward and reversed edge messages at each layer.

        :param inputs: Dictionary containing input tensors required for feature
            computation
        :param use_manual_attention: Whether to use manual attention computation
            (required for double backward when edge vectors require gradients)
        :return: Tuple of two lists:
            - List of node feature tensors from the final GNN layer
            - List of edge feature tensors from the final GNN layer
        """
        node_features_list: List[torch.Tensor] = []
        edge_features_list: List[torch.Tensor] = []

        input_node_embeddings = self.node_embedders[0](inputs["element_indices_nodes"])
        input_edge_embeddings = self.edge_embedder(inputs["element_indices_neighbors"])
        # Compute conditioning embedding once: same inputs at every GNN layer.
        cond_embedding: Optional[torch.Tensor] = None
        if self.system_conditioning is not None:
            cond_embedding = self.system_conditioning(
                inputs["charge"],
                inputs["spin_multiplicity"],
                inputs["system_indices"],
            )

        for (
            combination_norm,
            combination_mlp,
            gnn_layer,
            gnn_layer_post_mp_node,
            gnn_layer_post_mp_edge,
        ) in zip(
            self.combination_norms,
            self.combination_mlps,
            self.gnn_layers,
            self.gnn_layers_post_mp_node,
            self.gnn_layers_post_mp_edge,
            strict=True,
        ):
            output_node_embeddings, output_edge_embeddings = gnn_layer(
                input_node_embeddings,
                input_edge_embeddings,
                inputs["element_indices_neighbors"],
                inputs["edge_vectors"],
                inputs["padding_mask"],
                inputs["edge_distances"],
                inputs["cutoff_factors"],
                use_manual_attention,
            )

            if cond_embedding is not None:
                output_node_embeddings = output_node_embeddings + cond_embedding

            # The GNN contraction happens by reordering the messages,
            # using a reversed neighbor list, so the new input message
            # from atom `j` to atom `i` in on the GNN layer N+1 is a
            # reversed message from atom `i` to atom `j` on the GNN layer N.
            input_node_embeddings = output_node_embeddings
            new_input_edge_embeddings = output_edge_embeddings.reshape(
                output_edge_embeddings.shape[0] * output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )[inputs["reverse_neighbor_index"]].reshape(
                output_edge_embeddings.shape[0],
                output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )
            # input_messages = 0.5 * (output_edge_embeddings + new_input_messages)
            concatenated = torch.cat(
                [output_edge_embeddings, new_input_edge_embeddings], dim=-1
            )
            input_edge_embeddings = (
                input_edge_embeddings
                + output_edge_embeddings
                + combination_mlp(combination_norm(concatenated))
            )

            # ===== BEGIN DIAGNOSTIC-RELATED ATTRIBUTES
            # Capture the node and edge features from this GNN layer post message
            # passing
            input_node_embeddings = gnn_layer_post_mp_node(input_node_embeddings)
            input_edge_embeddings = gnn_layer_post_mp_edge(input_edge_embeddings)

            # ===== END DIAGNOSTIC-RELATED ATTRIBUTES

        node_features_list.append(input_node_embeddings)
        edge_features_list.append(input_edge_embeddings)
        return node_features_list, edge_features_list

    def _residual_featurization_impl(
        self, inputs: Dict[str, torch.Tensor], use_manual_attention: bool
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Residual featurization: saves intermediate features from each GNN layer
        for use in readout. Averages forward and reversed edge messages between layers.

        :param inputs: Dictionary containing input tensors required for feature
            computation
        :param use_manual_attention: Whether to use manual attention computation
            (required for double backward when edge vectors require gradients)
        :return: Tuple of two lists:
            - List of node feature tensors from all GNN layers
            - List of edge feature tensors from all GNN layers
        """
        node_features_list: List[torch.Tensor] = []
        edge_features_list: List[torch.Tensor] = []
        input_edge_embeddings = self.edge_embedder(inputs["element_indices_neighbors"])
        # Compute conditioning embedding once: same inputs at every GNN layer.
        cond_embedding: Optional[torch.Tensor] = None
        if self.system_conditioning is not None:
            cond_embedding = self.system_conditioning(
                inputs["charge"],
                inputs["spin_multiplicity"],
                inputs["system_indices"],
            )
        for node_embedder, gnn_layer in zip(
            self.node_embedders, self.gnn_layers, strict=True
        ):
            input_node_embeddings = node_embedder(inputs["element_indices_nodes"])
            output_node_embeddings, output_edge_embeddings = gnn_layer(
                input_node_embeddings,
                input_edge_embeddings,
                inputs["element_indices_neighbors"],
                inputs["edge_vectors"],
                inputs["padding_mask"],
                inputs["edge_distances"],
                inputs["cutoff_factors"],
                use_manual_attention,
            )
            if cond_embedding is not None:
                output_node_embeddings = output_node_embeddings + cond_embedding

            node_features_list.append(output_node_embeddings)
            edge_features_list.append(output_edge_embeddings)

            # The GNN contraction happens by reordering the messages,
            # using a reversed neighbor list, so the new input message
            # from atom `j` to atom `i` in on the GNN layer N+1 is a
            # reversed message from atom `i` to atom `j` on the GNN layer N.
            # (Flatten, index, and reshape to the original shape)
            new_input_messages = output_edge_embeddings.reshape(
                output_edge_embeddings.shape[0] * output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )[inputs["reverse_neighbor_index"]].reshape(
                output_edge_embeddings.shape[0],
                output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )
            input_edge_embeddings = 0.5 * (input_edge_embeddings + new_input_messages)
        return node_features_list, edge_features_list

    def _calculate_last_layer_features(
        self,
        node_features_list: List[torch.Tensor],
        edge_features_list: List[torch.Tensor],
        head_output_names: List[str],
    ) -> Tuple[Dict[str, List[torch.Tensor]], Dict[str, List[torch.Tensor]]]:
        """
        Apply output-specific heads to node and edge features from each GNN layer.
        Returns dictionaries mapping output names to lists of head-transformed features.

        :param node_features_list: List of node feature tensors from each GNN layer.
        :param edge_features_list: List of edge feature tensors from each GNN layer.
        :param head_output_names: Names of the outputs whose heads are evaluated.
        :return: Tuple of two dictionaries:
            - Dictionary mapping output names to lists of node last layer features
            - Dictionary mapping output names to lists of edge last layer features
        """
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]] = {}
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]] = {}

        # Calculating node last layer features
        for output_name, node_heads in self.node_heads.items():
            if output_name in head_output_names:
                node_last_layer_features_dict[output_name] = []
                heads_per_readout_layer = self.heads_per_readout_layer[output_name]
                for i, node_head in enumerate(node_heads):
                    node_last_layer_features_dict[output_name].append(
                        node_head(node_features_list[i // heads_per_readout_layer])
                    )

        # Calculating edge last layer features
        for output_name, edge_heads in self.edge_heads.items():
            if output_name in head_output_names:
                edge_last_layer_features_dict[output_name] = []
                heads_per_readout_layer = self.heads_per_readout_layer[output_name]
                for i, edge_head in enumerate(edge_heads):
                    edge_last_layer_features_dict[output_name].append(
                        edge_head(edge_features_list[i // heads_per_readout_layer])
                    )

        return node_last_layer_features_dict, edge_last_layer_features_dict

    def _calculate_atomic_predictions(
        self,
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        padding_mask: torch.Tensor,
        cutoff_factors: torch.Tensor,
        requested_output_names: List[str],
        element_indices_nodes: torch.Tensor,
        present_types: Optional[torch.Tensor] = None,
        per_edge_last_layers: bool = False,
    ) -> Tuple[
        Dict[str, List[List[torch.Tensor]]], Dict[str, List[List[torch.Tensor]]]
    ]:
        """
        Apply final linear layers to last layer features to produce
        per-atom predictions. Handles multiple blocks per output and sums
        edge contributions with cutoff weighting.

        Each block reads the last layer features of its head.
        Last layers conditioned on atomic type use the type of the central atom. The
        edge last layers of the outputs in ``pool_edges`` are applied to the
        cutoff-weighted sum of the edge features, which is exact as they are linear,
        except with ``per_edge_last_layers`` (for the diagnostic hooks).

        :param node_last_layer_features_dict: Dictionary mapping output names to
            lists of node last layer features.
        :param edge_last_layer_features_dict: Dictionary mapping output names to
            lists of edge last layer features.
        :param padding_mask: Boolean mask indicating real vs padded neighbors
            [n_atoms, max_num_neighbors].
        :param cutoff_factors: Tensor of cutoff factors for edge distances
            [n_atoms, max_num_neighbors].
        :param requested_output_names: Names of the target outputs to compute.
        :param element_indices_nodes: Index of the atomic type of each atom
            [n_atoms].
        :param present_types: Sorted indices of the atomic types present in the
            batch, required by the last layers conditioned on atomic type.
        :param per_edge_last_layers: Whether to apply all the edge last layers to each
            edge before pooling over neighbors.
        :return: Tuple of two dictionaries:
            - Dictionary mapping output names to lists of lists of node atomic
              prediction tensors (one list per GNN layer, one tensor per block)
            - Dictionary mapping output names to lists of lists of edge atomic
              prediction tensors (one list per GNN layer, one tensor per block)
        """
        node_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]] = {}
        edge_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]] = {}

        # Computing node atomic predictions. Since we have last layer features
        # for each GNN layer, and each last layer can have multiple blocks,
        # we apply each last layer block to each of the last layer features.

        for output_name, node_last_layers in self.node_last_layers.items():
            if output_name in requested_output_names:
                node_atomic_predictions_dict[output_name] = torch.jit.annotate(
                    List[List[torch.Tensor]], []
                )
                heads_per_readout_layer = self.heads_per_readout_layer[output_name]
                for i, node_last_layer in enumerate(node_last_layers):
                    node_atomic_predictions_by_block: List[torch.Tensor] = []
                    for j, node_last_layer_by_block in enumerate(
                        node_last_layer.values()
                    ):
                        node_last_layer_features = node_last_layer_features_dict[
                            output_name
                        ][i * heads_per_readout_layer + j % heads_per_readout_layer]
                        node_atomic_predictions_by_block.append(
                            node_last_layer_by_block(
                                node_last_layer_features,
                                element_indices_nodes,
                                present_types,
                            )
                        )
                    node_atomic_predictions_dict[output_name].append(
                        node_atomic_predictions_by_block
                    )

        # Computing edge atomic predictions. Following the same logic as above,
        # we (1) iterate over the last layer features and last layer blocks, and (2)
        # sum the edge features with cutoff factors to get their per-node contribution.
        # The cutoff factors of padded neighbors are zero, so pooling needs no mask.
        for output_name, edge_last_layers in self.edge_last_layers.items():
            if output_name in requested_output_names:
                edge_atomic_predictions_dict[output_name] = torch.jit.annotate(
                    List[List[torch.Tensor]], []
                )
                heads_per_readout_layer = self.heads_per_readout_layer[output_name]
                pool_edges = self.pool_edges[output_name] and not per_edge_last_layers
                # pooled edge features, by index in the list of last layer features
                pooled_edge_last_layer_features: Dict[int, torch.Tensor] = {}
                for i, edge_last_layer in enumerate(edge_last_layers):
                    edge_atomic_predictions_by_block: List[torch.Tensor] = []
                    for j, edge_last_layer_by_block in enumerate(
                        edge_last_layer.values()
                    ):
                        k = i * heads_per_readout_layer + j % heads_per_readout_layer
                        edge_last_layer_features = edge_last_layer_features_dict[
                            output_name
                        ][k]
                        if pool_edges:
                            if k not in pooled_edge_last_layer_features:
                                pooled_edge_last_layer_features[k] = torch.bmm(
                                    cutoff_factors.unsqueeze(1),
                                    edge_last_layer_features,
                                ).squeeze(1)
                            edge_atomic_predictions_by_block.append(
                                edge_last_layer_by_block(
                                    pooled_edge_last_layer_features[k],
                                    element_indices_nodes,
                                    present_types,
                                    cutoff_factors.sum(dim=1, keepdim=True),
                                )
                            )
                        else:
                            edge_atomic_predictions = edge_last_layer_by_block(
                                edge_last_layer_features,
                                element_indices_nodes,
                                present_types,
                            )
                            expanded_padding_mask = padding_mask[..., None].repeat(
                                1, 1, edge_atomic_predictions.shape[2]
                            )
                            edge_atomic_predictions = torch.where(
                                ~expanded_padding_mask, 0.0, edge_atomic_predictions
                            )
                            edge_atomic_predictions_by_block.append(
                                (
                                    edge_atomic_predictions * cutoff_factors[:, :, None]
                                ).sum(dim=1)
                            )
                    edge_atomic_predictions_dict[output_name].append(
                        edge_atomic_predictions_by_block
                    )

        return node_atomic_predictions_dict, edge_atomic_predictions_dict


def process_non_conservative_stress(
    tensor: torch.Tensor,
    cells: torch.Tensor,
    system_indices: torch.Tensor,
    num_properties: int,
) -> torch.Tensor:
    """
    Symmetrizes and normalizes by the volume rank-2 Cartesian tensors that are meant
    to predict the non-conservative stress.

    :param tensor: Tensor of shape [n_atoms, 9 * num_properties].
    :param cells: Stacked cell tensors, shape ``(num_systems, 3, 3)``.
    :param system_indices: Tensor mapping each atom to its system index [n_atoms].
    :param num_properties: Number of properties in the tensor (e.g., 6 for stress).
    :return: Symmetrized tensor of shape [n_atoms, 3, 3, num_properties], divided by the
        cell volume.
    """
    # Reshape to 3x3 matrix per atom
    tensor_as_three_by_three = tensor.reshape(-1, 3, 3, num_properties)

    # Normalize by cell volume
    volumes = torch.abs(torch.det(cells))
    # Zero volume can happen due to metatomic's convention of zero cell
    # vectors for non-periodic directions. The actual volume is +inf
    volumes[volumes == 0.0] = torch.inf
    volumes_by_atom = volumes[system_indices].unsqueeze(1).unsqueeze(2).unsqueeze(3)
    tensor_as_three_by_three = tensor_as_three_by_three / volumes_by_atom

    # Symmetrize
    tensor_as_three_by_three = (
        tensor_as_three_by_three + tensor_as_three_by_three.transpose(1, 2)
    ) / 2.0

    return tensor_as_three_by_three
