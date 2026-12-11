import metatensor.torch as mts
import torch

from metatrain.utils.data.atomic_basis_helpers import densify_atomic_basis_dataset_info


def model_update_v1_v2(checkpoint: dict) -> None:
    """
    Update a v1 model checkpoint to v2.

    :param checkpoint: The checkpoint to update.
    """

    # Before this update, the model stored the dataset_info in a sparse format
    # for atomic basis targets but worked in the dense format. After this update,
    # the model works in whatever format the dataset_info is stored in,
    # so to keep the checkpoint compatible we need to densify the stored dataset_info.
    checkpoint["model_data"]["dataset_info"] = densify_atomic_basis_dataset_info(
        checkpoint["model_data"]["dataset_info"]
    )


def model_update_v2_v3(checkpoint: dict, prefix: str = "") -> None:
    """
    Update model checkpoint from version 2 to version 3.

    The model now uses metatensor's ``nn.Module`` and ``register_buffer`` instead of
    manually tracking the data.

    :param checkpoint: The checkpoint to update.
    :param prefix: Prefix prepended to the state_dict keys of the composition model
        (e.g. ``"additive_models.0."`` when the composition model is nested inside
        another architecture's ``additive_models[0]``).
    """
    scaler_key = f"{prefix}model"
    for key in ["model_state_dict", "best_model_state_dict"]:
        if (state_dict := checkpoint.get(key)) is None:
            continue

        # If both model_state_dict and best_model_state_dict point to the same
        # dict, the upgrade was already applied in the first iteration.
        if f"{scaler_key}._mts_helper" in state_dict:
            continue

        # The TensorMaps are cast to the dtype of `empty_tensor` when loading, and
        # the dummy buffer tracks the model dtype. Both should match the dtype of
        # the stored weights (usually float64) to avoid losing precision.
        dummy_buffer = state_dict[f"{prefix}dummy_buffer"]
        dtype = dummy_buffer.dtype
        for target_name in checkpoint["model_data"]["dataset_info"].targets:
            buffer_key = f"{prefix}{target_name}_composition_buffer"
            if buffer_key in state_dict:
                dtype = mts.load_buffer(state_dict[buffer_key]).block(0).values.dtype
                break

        state_dict[f"{prefix}dummy_buffer"] = dummy_buffer.to(dtype)
        empty_tensor = torch.zeros(0, dtype=dtype, device=dummy_buffer.device)

        extra_state: dict[str, dict] = {"weights": {}}
        state_dict[f"{prefix}_mts_helper"] = empty_tensor
        state_dict[f"{prefix}_extra_state"] = {}

        for target_name in checkpoint["model_data"]["dataset_info"].targets:
            buffer_key = f"{prefix}{target_name}_composition_buffer"
            if buffer_key not in state_dict:
                continue

            extra_state["weights"][target_name] = (
                "metatensor.TensorMap",
                state_dict.pop(buffer_key),
                empty_tensor,
            )

        state_dict[f"{scaler_key}._mts_helper"] = empty_tensor
        state_dict[f"{scaler_key}._extra_state"] = extra_state


def trainer_update_v1_v2(checkpoint: dict) -> None:
    """
    Update a v1 Trainer checkpoint to v2.

    v2 added the ``distributed``, ``distributed_port`` and ``num_workers``
    training hypers. A missing ``distributed`` or ``num_workers`` means
    automatic behavior, so only the port needs a value.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["train_hypers"]["distributed_port"] = checkpoint["train_hypers"].get(
        "distributed_port", 39591
    )


def trainer_update_v2_v3(checkpoint: dict) -> None:
    """
    Update a v2 Trainer checkpoint to v3.

    The densify_atomic_basis hyperparameter was added in v3, and it
    defaults to True, which keeps the old behavior.

    :param checkpoint: The checkpoint to update.
    """
    checkpoint["train_hypers"]["densify_atomic_basis"] = True
