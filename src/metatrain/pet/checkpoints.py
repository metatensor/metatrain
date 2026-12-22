import metatensor.torch as mts
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap

from metatrain.scaler.checkpoints import update_per_property_scales
from metatrain.utils.data.atomic_basis_helpers import densify_atomic_basis_dataset_info
from metatrain.utils.data.legacy_names import upgrade_legacy_non_conservative_force


###########################
# MODEL ###################
###########################


def model_update_v1_v2(checkpoint: dict) -> None:
    """
    Update a v1 checkpoint to v2.

    :param checkpoint: The checkpoint to update.
    """
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is not None:
            if "additive_models.0.model.type_to_index" not in state_dict:
                state_dict["additive_models.0.model.type_to_index"] = state_dict.pop(
                    "additive_models.0.type_to_index"
                )


def model_update_v2_v3(checkpoint: dict) -> None:
    """
    Update a v2 checkpoint to v3.

    :param checkpoint: The checkpoint to update.
    """
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is not None:
            if "train_hypers" in checkpoint:
                finetune_config = checkpoint["train_hypers"].get("finetune", {})
            else:
                finetune_config = {}
            state_dict["finetune_config"] = finetune_config


def model_update_v3_v4(checkpoint: dict) -> None:
    """
    Update a v3 checkpoint to v4.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["epoch"] = checkpoint.get("epoch")
    checkpoint["best_epoch"] = checkpoint.get("best_epoch")

    if checkpoint["best_model_state_dict"] is not None:
        checkpoint["best_model_state_dict"] = checkpoint.get("best_model_state_dict")


def model_update_v4_v5(checkpoint: dict) -> None:
    """
    Update a v4 checkpoint to v5.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["model_data"]["dataset_info"]._atomic_types = list(
        checkpoint["model_data"]["dataset_info"]._atomic_types
    )


def model_update_v5_v6(checkpoint: dict) -> None:
    """
    Update a v5 checkpoint to v6.

    :param checkpoint: The checkpoint to update.
    """
    if not checkpoint["best_model_state_dict"]:
        checkpoint["best_model_state_dict"] = checkpoint["model_state_dict"]


def model_update_v6_v7(checkpoint: dict) -> None:
    """
    Update model checkpoint from version 6 to version 7.

    :param checkpoint: The checkpoint to be updated.
    """
    # this update consists in changes in the scaler
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is not None:
            if (
                "scaler.scales" not in state_dict
                and "scaler.dummy_buffer" in state_dict
                and "scaler.model.type_to_index" in state_dict
            ):
                continue  # already updated
            old_scales_tensor = state_dict.pop("scaler.scales")
            old_output_name_to_output_index = {}
            for target_index, target_name in enumerate(
                checkpoint["model_data"]["dataset_info"].targets.keys()
            ):
                old_output_name_to_output_index[target_name] = target_index
            state_dict["scaler.dummy_buffer"] = torch.tensor(
                [0.0], dtype=old_scales_tensor.dtype
            )
            state_dict["scaler.model.type_to_index"] = state_dict[
                "additive_models.0.model.type_to_index"
            ]
            for target_name, target_info in checkpoint["model_data"][
                "dataset_info"
            ].targets.items():
                layout = target_info.layout
                if layout.sample_names == ["system"]:
                    samples = Labels(["atomic_type"], torch.tensor([[-1]]))

                elif layout.sample_names == ["system", "atom"]:
                    samples = Labels(
                        ["atomic_type"],
                        torch.arange(
                            len(checkpoint["model_data"]["dataset_info"].atomic_types)
                        ).reshape(-1, 1),
                    )
                else:
                    raise ValueError(  # will never happen
                        "Unknown sample kind. Please contact the developers."
                    )
                scales_tensormap = TensorMap(
                    keys=layout.keys,
                    blocks=[
                        TensorBlock(
                            values=torch.full(  # important when scale_targets=False
                                (len(samples), len(block.properties)),
                                old_scales_tensor[
                                    old_output_name_to_output_index[target_name]
                                ],
                                dtype=torch.float64,
                            ),
                            samples=samples,
                            components=[],
                            properties=block.properties,
                        )
                        for block in layout.blocks()
                    ],
                )
                state_dict[f"scaler.{target_name}_scaler_buffer"] = mts.save_buffer(
                    mts.make_contiguous(scales_tensormap)
                )


def model_update_v7_v8(checkpoint: dict) -> None:
    """
    Update a v7 checkpoint to v8.

    :param checkpoint: The checkpoint to update.
    """
    if "node_embedding.weight" in checkpoint["model_state_dict"]:
        ##############################################
        # **Updating the large-scale PET checkpoints**
        ##############################################

        checkpoint["model_data"]["model_hypers"]["normalization"] = "RMSNorm"
        checkpoint["model_data"]["model_hypers"]["activation"] = "SwiGLU"
        checkpoint["model_data"]["model_hypers"]["d_node"] = (
            4 * checkpoint["model_data"]["model_hypers"]["d_pet"]
        )
        checkpoint["model_data"]["model_hypers"]["transformer_type"] = "PreLN"
        checkpoint["model_data"]["model_hypers"]["featurizer_type"] = "feedforward"
        checkpoint["model_data"]["model_hypers"]["d_feedforward"] = (
            2 * checkpoint["model_data"]["model_hypers"]["d_pet"]
        )
        if (state_dict := checkpoint.get("model_state_dict")) is not None:
            new_state_dict = {}
            for k, v in state_dict.items():
                if "embedding." in k and "node" not in k:
                    k = k.replace("embedding.", "edge_embedder.")
                    v = v[:-1, :]  # removing the embedding for padding +1 type
                if "node_embedding." in k:
                    k = k.replace("node_embedding.", "node_embedders.0.")
                    v = v[:-1, :]  # removing the embedding for padding +1 type
                if ".neighbor_embedder." in k:
                    v = v[:-1, :]  # removing the embedding for padding +1 type
                if "combination_rmsnorms" in k:
                    k = k.replace("combination_rmsnorms", "combination_norms")
                new_state_dict[k] = v
            checkpoint["model_state_dict"] = new_state_dict

        # for the large-scale checkpoints, the model for evaluation is always
        # taken to be the last
        checkpoint["best_model_state_dict"] = checkpoint["model_state_dict"]

    else:
        ###############################################
        # **Updating the standard old PET checkpoints**
        ###############################################

        # Adding the option for choosing the normalization type
        if "normalization" not in checkpoint["model_data"]["model_hypers"]:
            checkpoint["model_data"]["model_hypers"]["normalization"] = "LayerNorm"
        # Adding the option for choosing the activation function
        if "activation" not in checkpoint["model_data"]["model_hypers"]:
            checkpoint["model_data"]["model_hypers"]["activation"] = "SiLU"
        # Setting the node features dimension to be the same as d_pet if not specified
        if "d_node" not in checkpoint["model_data"]["model_hypers"]:
            checkpoint["model_data"]["model_hypers"]["d_node"] = checkpoint[
                "model_data"
            ]["model_hypers"]["d_pet"]
        # Setting the default transformer type to PostLN if not specified
        if "transformer_type" not in checkpoint["model_data"]["model_hypers"]:
            checkpoint["model_data"]["model_hypers"]["transformer_type"] = "PostLN"
        if "featurizer_type" not in checkpoint["model_data"]["model_hypers"]:
            checkpoint["model_data"]["model_hypers"]["featurizer_type"] = "residual"
        for key in ["model_state_dict", "best_model_state_dict"]:
            if (state_dict := checkpoint.get(key)) is not None:
                new_state_dict = {}
                for k, v in state_dict.items():
                    # Replacing the nn.Sequential MLP with a custom FeedForward module
                    if ".mlp.0" in k:
                        k = k.replace(".mlp.0", ".mlp.w_in")
                    if ".mlp.3" in k:
                        k = k.replace(".mlp.3", ".mlp.w_out")
                    # Moving the node embedder to a top-level PET model attribute
                    if "embedding." in k:
                        k = k.replace("embedding.", "edge_embedder.")
                        v = v[:-1, :]  # removing the embedding for padding +1 type
                    if ".node_embedder." in k:
                        key_content = k.split(".")
                        k = ".".join(
                            ["node_embedders", key_content[1], key_content[-1]]
                        )
                        v = v[:-1, :]  # removing the embedding for padding +1 type
                    if ".neighbor_embedder." in k:
                        v = v[:-1, :]  # removing the embedding for padding +1 type
                    new_state_dict[k] = v
                checkpoint[key] = new_state_dict


def model_update_v8_v9(checkpoint: dict) -> None:
    """
    Update a v8 checkpoint to v9.

    :param checkpoint: The checkpoint to update.
    """
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is not None:
            if "finetune_config" in state_dict:
                if "inherit_heads" not in state_dict["finetune_config"]:
                    state_dict["finetune_config"]["inherit_heads"] = {}
                if "method" not in state_dict["finetune_config"]:
                    state_dict["finetune_config"]["method"] = "full"


def model_update_v9_v10(checkpoint: dict) -> None:
    """
    Update a v9 checkpoint to v10.

    :param checkpoint: The checkpoint to update.
    """
    # Adding the num_neighbors_adaptive hyperparameter if not present
    if "num_neighbors_adaptive" not in checkpoint["model_data"]["model_hypers"]:
        checkpoint["model_data"]["model_hypers"]["num_neighbors_adaptive"] = None
    if "cutoff_function" not in checkpoint["model_data"]["model_hypers"]:
        checkpoint["model_data"]["model_hypers"]["cutoff_function"] = "Cosine"


def model_update_v10_v11(checkpoint: dict) -> None:
    """
    Update a v10 checkpoint to v11.

    :param checkpoint: The checkpoint to update.
    """
    # Adding the attention_temperature hyperparameter if not present
    if "attention_temperature" not in checkpoint["model_data"]["model_hypers"]:
        checkpoint["model_data"]["model_hypers"]["attention_temperature"] = 1.0


def model_update_v11_v12(checkpoint: dict) -> None:
    """
    Update a v11 checkpoint to v12.

    Old checkpoints were trained with the grid-based adaptive cutoff;
    pin them to "grid" so reload behaviour matches what they were trained
    with. New trainings default to "solver" via ``ModelHypers``.

    :param checkpoint: The checkpoint to update.
    """
    if "adaptive_cutoff_method" not in checkpoint["model_data"]["model_hypers"]:
        checkpoint["model_data"]["model_hypers"]["adaptive_cutoff_method"] = "grid"


def model_update_v12_v13(checkpoint: dict) -> None:
    """
    Update a v12 checkpoint to v13.

    Adds per-property scales to comply with the scaler changes introduced in
    https://github.com/metatensor/metatrain/pull/1107.

    :param checkpoint: The checkpoint to update.
    """
    update_per_property_scales(checkpoint)


def model_update_v13_v14(checkpoint: dict) -> None:
    """
    Update a v13 checkpoint to v14.

    Old checkpoints used the main ``cutoff_width`` as the taper width of the
    adaptive cutoff scheme. Pin ``cutoff_width_adaptive`` to that value so
    reload behaviour matches what they were trained with. New trainings
    default to ``1.0`` via ``ModelHypers``.

    :param checkpoint: The checkpoint to update.
    """
    if "cutoff_width_adaptive" not in checkpoint["model_data"]["model_hypers"]:
        checkpoint["model_data"]["model_hypers"]["cutoff_width_adaptive"] = checkpoint[
            "model_data"
        ]["model_hypers"]["cutoff_width"]


def model_update_v14_v15(checkpoint: dict) -> None:
    """
    Update a v14 checkpoint to v15.

    Adds the system-conditioning hyperparameters introduced on this version,
    disabled by default so existing models keep their behaviour.

    :param checkpoint: The checkpoint to update.
    """
    hypers = checkpoint["model_data"]["model_hypers"]
    if "system_conditioning" not in hypers:
        hypers["system_conditioning"] = False
    if "max_charge" not in hypers:
        hypers["max_charge"] = 10
    if "max_spin_multiplicity" not in hypers:
        hypers["max_spin_multiplicity"] = 10


def model_update_v15_v16(checkpoint: dict) -> None:
    """
    Update a v15 checkpoint to v16.

    The pure-PyTorch backend of PET (GNN layers, embedders, heads, last layers, the
    diagnostic identity modules and the ``species_to_species_index`` buffer) was
    extracted into a ``PETBackend`` submodule registered as ``self.backend``.
    These prefixes the affected ``state_dict`` keys with ``backend.``, leaving the
    additive models, scaler, long-range featurizer and ``finetune_config`` untouched.

    :param checkpoint: The checkpoint to update.
    """
    moved_prefixes = (
        "gnn_layers.",
        "node_embedders.",
        "edge_embedder.",
        "combination_norms.",
        "combination_mlps.",
        "node_heads.",
        "edge_heads.",
        "node_last_layers.",
        "edge_last_layers.",
        "gnn_layers_post_mp_node.",
        "gnn_layers_post_mp_edge.",
        "node_backbone.",
        "edge_backbone.",
        "species_to_species_index",
        "system_conditioning.",
    )
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is not None:
            # Rebuild the dict in the original order with the moved keys renamed, so
            # that the order-sensitive dtype probe in ``load_checkpoint`` keeps working.
            updated = {}
            for name, value in state_dict.items():
                if name.startswith(moved_prefixes):
                    updated[f"backend.{name}"] = value
                    if name.startswith("system_conditioning."):
                        # ``PET`` aliases ``self.system_conditioning`` to the backend
                        # module, so these entries appear under both names.
                        updated[name] = value
                else:
                    updated[name] = value
            checkpoint[key] = updated


def model_update_v16_v17(checkpoint: dict) -> None:
    """
    Update a v16 checkpoint to v17.

    It removes the additive models and scaler from the model checkpoint,
    as this is now handled by the MetatrainModel wrapper.

    :param checkpoint: The checkpoint to update.
    """
    removed_prefixes = (
        "additive_models.",
        "scaler.",
    )
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is not None:
            for k in list(state_dict):
                for prefix in removed_prefixes:
                    if k.startswith(prefix):
                        state_dict.pop(k)

    # Before this update, the model stored the dataset_info in a sparse format
    # for atomic basis targets but worked in the dense format. After this update,
    # the model works in whatever format the dataset_info is stored in,
    # so to keep the checkpoint compatible we need to densify the stored dataset_info.
    checkpoint["model_data"]["dataset_info"] = densify_atomic_basis_dataset_info(
        checkpoint["model_data"]["dataset_info"]
    )


def model_update_v17_v18(checkpoint: dict) -> None:
    """
    Update model checkpoint from version 17 to version 18.

    :param checkpoint: The checkpoint to update.
    """
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is None:
            continue

        # If both model_state_dict and best_model_state_dict point to the same
        # dict, the upgrade was already applied in the first iteration.
        if "_mts_helper" in state_dict:
            continue
        reference = next(v for v in state_dict.values() if isinstance(v, torch.Tensor))
        empty_tensor = torch.zeros(0, dtype=reference.dtype, device=reference.device)

        state_dict["_mts_helper"] = empty_tensor
        state_dict["_extra_state"] = {}


def model_update_v18_v19(checkpoint: dict) -> None:
    """
    Update model checkpoint from version 18 to version 19.

    Adds the ``smooth_attention_cutoff`` hyperparameter. Models trained before it
    existed added the logarithm of the cutoff function to all attention scores.

    :param checkpoint: The checkpoint to update.
    """
    model_hypers = checkpoint["model_data"]["model_hypers"]
    if "smooth_attention_cutoff" not in model_hypers:
        model_hypers["smooth_attention_cutoff"] = False


def model_update_v19_v20(checkpoint: dict) -> None:
    """
    Update a v19 checkpoint to v20.

    It adds the ``head_type``, ``num_head_layers`` and ``readout_type``
    hyperparameters, with the values reproducing the previous architecture. The
    ``state_dict`` is unchanged.

    :param checkpoint: The checkpoint to update.
    """
    hypers = checkpoint["model_data"]["model_hypers"]
    hypers["head_type"] = "per_target"
    hypers["num_head_layers"] = 2
    hypers["readout_type"] = None


def model_update_v20_v21(checkpoint: dict) -> None:
    """
    Update model checkpoint from version 20 to version 21.

    Adds the ``variable_num_neighbors_adaptive`` hyperparameter,
    and sets it to ``None`` for checkpoints that don't have it.

    :param checkpoint: The checkpoint to update.
    """
    model_hypers = checkpoint["model_data"]["model_hypers"]
    if "variable_num_neighbors_adaptive" not in model_hypers:
        model_hypers["variable_num_neighbors_adaptive"] = None


def model_update_v21_v22(checkpoint: dict) -> None:
    """
    Update a v21 checkpoint to v22.

    Rename the legacy ``non_conservative_forces`` property label (and target key,
    when still plural) to ``non_conservative_force``. Checkpoints saved before the
    rename keep the plural name, which no longer matches the layouts built for
    fine-tuning.

    :param checkpoint: The checkpoint to update.
    """
    upgrade_legacy_non_conservative_force(checkpoint)


###########################
# TRAINER #################
###########################


def trainer_update_v1_v2(checkpoint: dict) -> None:
    """
    Update a v1 Trainer checkpoint to v2.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["train_hypers"]["scheduler_factor"] = checkpoint["train_hypers"].get(
        "scheduler_factor", 0.5
    )


def trainer_update_v2_v3(checkpoint: dict) -> None:
    """
    Update a v2 Trainer checkpoint to v3.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["best_epoch"] = checkpoint.get("best_epoch")


def trainer_update_v3_v4(checkpoint: dict) -> None:
    """
    Update a v3 Trainer checkpoint to v4.

    :param checkpoint: The checkpoint to update.
    """
    old_loss_hypers = checkpoint["train_hypers"]["loss"].copy()
    dataset_info = checkpoint["model_data"]["dataset_info"]
    new_loss_hypers = {}

    for target_name in dataset_info.targets.keys():
        new_loss_hypers[target_name] = {
            "type": old_loss_hypers["type"],
            "weight": old_loss_hypers["weights"].get(target_name, 1.0),
            "reduction": old_loss_hypers["reduction"],
            "sliding_factor": old_loss_hypers.get("sliding_factor", None),
        }
    checkpoint["train_hypers"]["loss"] = new_loss_hypers


def trainer_update_v4_v5(checkpoint: dict) -> None:
    """
    Update a v4 Trainer checkpoint to v5.

    :param checkpoint: The checkpoint to update.
    """
    raise ValueError(
        "In order to use this checkpoint, you need metatrain 2025.10 or earlier. "
        "You can install it with `pip install metatrain==2025.10`."
    )


def trainer_update_v5_v6(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 5 to version 6.

    :param checkpoint: The checkpoint to update.
    """
    # num_workers=0 means that the main process will do the data loading, which is
    # equivalent to not setting it (this was the behavior before v6)
    checkpoint["train_hypers"]["num_workers"] = 0


def trainer_update_v6_v7(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 6 to version 7.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["train_hypers"]["fixed_scaling_weights"] = {}


def trainer_update_v7_v8(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 7 to version 8.

    :param checkpoint: The checkpoint to update.
    """
    # remove all entries in the loss `sliding_factor`
    old_loss_hypers = checkpoint["train_hypers"]["loss"].copy()
    dataset_info = checkpoint["model_data"]["dataset_info"]
    new_loss_hypers = {}

    for target_name in dataset_info.targets.keys():
        # retain everything except sliding_factor for each target
        new_loss_hypers[target_name] = {
            k: v
            for k, v in old_loss_hypers[target_name].items()
            if k != "sliding_factor"
        }

    checkpoint["train_hypers"]["loss"] = new_loss_hypers


def trainer_update_v8_v9(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 7 to version 8.

    :param checkpoint: The checkpoint to update.
    """
    # Adding the empty finetune config if not present
    if "finetune" not in checkpoint["train_hypers"]:
        checkpoint["train_hypers"]["finetune"] = {
            "read_from": None,
            "method": "full",
            "config": {},
            "inherit_heads": {},
        }


def trainer_update_v9_v10(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 9 to version 10.

    :param checkpoint: The checkpoint to update.
    """
    # Ensuring that the finetune read_from is None if not specified
    checkpoint["train_hypers"]["remove_composition_contribution"] = True


def trainer_update_v10_v11(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 10 to version 11.

    :param checkpoint: The checkpoint to update.
    """
    # - Remove the ``remove_composition_contribution`` hyper.
    # - Rename ``fixed_composition_weights`` to ``atomic_baseline``.
    # - If ``remove_composition_contribution`` is False, set all atomic baselines
    #   to 0.0 for all targets.
    use_atomic_baseline = checkpoint["train_hypers"].pop(
        "remove_composition_contribution"
    )
    atomic_baseline = checkpoint["train_hypers"].pop("fixed_composition_weights")

    if not use_atomic_baseline:
        # Just set
        dataset_info = checkpoint["model_data"]["dataset_info"]
        atomic_baseline = {target_name: 0.0 for target_name in dataset_info.targets}

    checkpoint["train_hypers"]["atomic_baseline"] = atomic_baseline


def trainer_update_v11_v12(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 11 to version 12.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["train_hypers"]["batch_atom_bounds"] = [None, None]


def trainer_update_v12_v13(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 12 to version 13.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["train_hypers"]["max_atoms_per_batch"] = None
    checkpoint["train_hypers"]["min_atoms_per_batch"] = 0


def trainer_update_v13_v14(checkpoint: dict) -> None:
    """
    Update trainer checkpoint from version 13 to version 14.

    The ``batch_atom_bounds`` field has been removed from the PET trainer
    schema (max-atom packing is now done by the sampler). ``batch_atom_bounds``
    was already inert whenever ``max_atoms_per_batch`` was set (packing
    disabled the post-hoc filter), so its bounds are only translated into the
    equivalent ``max_atoms_per_batch`` / ``min_atoms_per_batch`` sampler
    settings when they were the mechanism actually in effect; otherwise the
    field is simply dropped.

    :param checkpoint: The checkpoint to update.
    """
    train_hypers = checkpoint["train_hypers"]
    min_bound, max_bound = train_hypers.pop("batch_atom_bounds", [None, None])
    if train_hypers.get("max_atoms_per_batch") is None:
        if max_bound is not None:
            train_hypers["max_atoms_per_batch"] = max_bound
        if min_bound is not None:
            train_hypers["min_atoms_per_batch"] = min_bound


def trainer_update_v14_v15(checkpoint: dict) -> None:
    """
    Deprecate the ``distributed`` hyperparameter.

    So that it doesn't show up in the restarting options.

    :param checkpoint: The checkpoint to update.
    """
    train_hypers = checkpoint["train_hypers"]
    if "distributed" in train_hypers and train_hypers["distributed"] is None:
        train_hypers.pop("distributed")


def trainer_update_v15_v16(checkpoint: dict) -> None:
    """
    Adds the extenders hyperparameter to the trainer hypers.

    :param checkpoint: The checkpoint to update.
    """
    train_hypers = checkpoint["train_hypers"]
    train_hypers["extenders"] = {}


def trainer_update_v16_v17(checkpoint: dict) -> None:
    """
    Adds the ``hold_fraction`` hyperparameter to the trainer hypers.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["train_hypers"]["hold_fraction"] = 0.0
