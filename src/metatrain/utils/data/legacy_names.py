"""Fixes for target names that metatomic has since renamed, in checkpoints and in
training options."""

import warnings
from typing import Any

import metatensor.torch as mts
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from omegaconf import DictConfig, ListConfig

from metatrain.utils.data.target_info import TargetInfo
from metatrain.utils.omegaconf import _rename_deprecated_target_names


# ``non_conservative_forces`` was renamed to ``non_conservative_force`` in
# metatomic 0.1.12 / metatrain #1153. Checkpoints trained before that still
# store the plural name as a property label (and sometimes as the target key).
LEGACY_NON_CONSERVATIVE_FORCE = "non_conservative_forces"
NON_CONSERVATIVE_FORCE = "non_conservative_force"


def rename_label_column(
    tensor_map: TensorMap, old_name: str, new_name: str
) -> TensorMap:
    """Return ``tensor_map`` with every ``old_name`` label column renamed.

    The input is returned unchanged when ``old_name`` does not appear.

    :param tensor_map: Tensor map whose label columns may use ``old_name``.
    :param old_name: Label name to replace.
    :param new_name: Label name to use instead.
    :return: ``tensor_map`` itself when nothing changed, otherwise a copy.
    """

    def column(labels: Labels) -> Labels:
        if old_name not in labels.names:
            return labels
        names = [new_name if name == old_name else name for name in labels.names]
        return Labels(names, labels.values)

    def block_uses_name(block: TensorBlock) -> bool:
        if old_name in block.samples.names or old_name in block.properties.names:
            return True
        if any(old_name in component.names for component in block.components):
            return True
        return any(block_uses_name(gradient) for _, gradient in block.gradients())

    if old_name not in tensor_map.keys.names and not any(
        block_uses_name(block) for block in tensor_map.blocks()
    ):
        return tensor_map

    blocks = []
    for block in tensor_map.blocks():
        renamed = TensorBlock(
            values=block.values,
            samples=column(block.samples),
            components=[column(component) for component in block.components],
            properties=column(block.properties),
        )
        for gradient_name, gradient in block.gradients():
            renamed.add_gradient(
                gradient_name,
                TensorBlock(
                    values=gradient.values,
                    samples=column(gradient.samples),
                    components=[column(component) for component in gradient.components],
                    properties=column(gradient.properties),
                ),
            )
        blocks.append(renamed)
    return TensorMap(keys=column(tensor_map.keys), blocks=blocks)


def _new_target_name(name: Any) -> Any:
    """Return the current name of a target that may use the legacy force name.

    :param name: Target name, or any other checkpoint value.
    :return: ``non_conservative_force`` for ``non_conservative_forces``, with any
        ``/<variant>`` suffix kept. Other values are returned unchanged.
    """
    if isinstance(name, str) and (
        name == LEGACY_NON_CONSERVATIVE_FORCE
        or name.startswith(f"{LEGACY_NON_CONSERVATIVE_FORCE}/")
    ):
        return NON_CONSERVATIVE_FORCE + name[len(LEGACY_NON_CONSERVATIVE_FORCE) :]
    return name


def _rename_target_info(target_info: TargetInfo) -> TargetInfo:
    layout = rename_label_column(
        target_info.layout, LEGACY_NON_CONSERVATIVE_FORCE, NON_CONSERVATIVE_FORCE
    )
    if layout is target_info.layout:
        return target_info
    return TargetInfo(
        layout=layout,
        quantity=target_info.quantity,
        unit=target_info.unit,
        description=target_info.description,
    )


def _rename_mapping(mapping: Any) -> None:
    """Rename the legacy force key inside dicts and lists stored in a checkpoint.

    Serialized tensor maps found on the way get their labels renamed as well.

    :param mapping: A checkpoint fragment. Nested dicts and lists are updated
        in place. Other objects are ignored.
    """
    if isinstance(mapping, dict):
        for key in list(mapping):
            new_key = _new_target_name(key)
            if new_key != key and new_key not in mapping:
                mapping[new_key] = mapping.pop(key)
        for key, value in mapping.items():
            mapping[key] = _rename_serialized_tensor_map(value)
            _rename_mapping(value)
    elif isinstance(mapping, list):
        for index, value in enumerate(mapping):
            if (new_value := _new_target_name(value)) != value:
                mapping[index] = new_value
            else:
                mapping[index] = _rename_serialized_tensor_map(value)
                _rename_mapping(value)


def _rename_serialized_tensor_map(value: Any) -> Any:
    """Rename the labels of a tensor map serialized by metatensor-learn.

    ``metatensor.learn.nn.Module`` keeps its tensor map buffers in ``_extra_state`` as
    ``("metatensor.TensorMap", buffer, empty_tensor)``. The scaler's scale tables are
    stored this way, with the property labels of their target.

    :param value: A checkpoint fragment.
    :return: The tuple with a renamed buffer, or ``value`` itself when it is not a
        serialized tensor map.
    """
    if (
        isinstance(value, tuple)
        and len(value) == 3
        and isinstance(value[0], str)
        and value[0] == "metatensor.TensorMap"
        and isinstance(value[1], torch.Tensor)
    ):
        return (value[0], _rename_buffer(value[1]), value[2])
    return value


def _rename_buffer(value: torch.Tensor) -> torch.Tensor:
    try:
        tensor_map = mts.load_buffer(value.detach().to("cpu"))
    except Exception:
        return value
    renamed = rename_label_column(
        tensor_map, LEGACY_NON_CONSERVATIVE_FORCE, NON_CONSERVATIVE_FORCE
    )
    if renamed is tensor_map:
        return value
    saved = mts.save_buffer(mts.make_contiguous(renamed))
    return saved.to(device=value.device)


def _rename_state_dict(state_dict: dict) -> dict:
    updated = {}
    for key, value in state_dict.items():
        # A path segment is renamed only when it is the legacy target name, as in
        # ``node_heads.non_conservative_forces.0.weight``, optionally followed by the
        # ``___<n>`` suffix of the last layers. Other targets that contain the name,
        # such as ``mtt::non_conservative_forces``, keep their keys.
        new_key = ".".join(
            _new_target_name(name) + separator + suffix
            for name, separator, suffix in (
                segment.partition("___") for segment in key.split(".")
            )
        )
        if (
            isinstance(value, torch.Tensor)
            and key.endswith("_buffer")
            and not key.endswith("dummy_buffer")
        ):
            value = _rename_buffer(value)
        elif not isinstance(value, torch.Tensor):
            _rename_mapping(value)
        updated[new_key] = value
    return updated


def upgrade_legacy_non_conservative_force(checkpoint: dict) -> None:
    """Rename ``non_conservative_forces`` to ``non_conservative_force`` in-place.

    Covers dataset layouts, serialized scaler and composition buffers (including the
    scale tables the scaler keeps in ``_extra_state``), state-dict key paths, and
    target-keyed model and training hypers (such as LLPR ensembles and SOAP-BPNN
    heads). Nested ``wrapped_model_checkpoint`` entries (LLPR) are updated as well.
    Checkpoints that already use the singular name are left unchanged.

    :param checkpoint: Checkpoint dictionary to update.
    """
    # architectures keep their dataset info under `model_data`, while the checkpoint
    # that the LLPR wrapper stores for the model it wraps keeps it at the top level
    model_data = checkpoint.get("model_data")
    for holder in (model_data if isinstance(model_data, dict) else None, checkpoint):
        if holder is None:
            continue
        _rename_mapping(holder.get("hypers"))
        _rename_mapping(holder.get("model_hypers"))
        dataset_info = holder.get("dataset_info")
        if dataset_info is not None and hasattr(dataset_info, "targets"):
            targets = dataset_info.targets
            _rename_mapping(targets)
            for name, target_info in list(targets.items()):
                targets[name] = _rename_target_info(target_info)

    for key in ("model_state_dict", "best_model_state_dict"):
        state_dict = checkpoint.get(key)
        if isinstance(state_dict, dict):
            checkpoint[key] = _rename_state_dict(state_dict)

    _rename_mapping(checkpoint.get("train_hypers"))

    wrapped = checkpoint.get("wrapped_model_checkpoint")
    if isinstance(wrapped, dict):
        upgrade_legacy_non_conservative_force(wrapped)


def _rename_target_names(names: Any, section: str) -> Any:
    """Rename deprecated target names in an option that gives one name or a list.

    :param names: A target name, a list of them, or any other option value, which is
        returned unchanged.
    :param section: Description of the option, used in the deprecation warnings.
    :return: ``names`` with the current target names.
    """
    if isinstance(names, str):
        return _rename_deprecated_target_names(ListConfig([names]), section)[0]
    if isinstance(names, ListConfig) and all(isinstance(n, str) for n in names):
        return _rename_deprecated_target_names(names, section)
    return names


def rename_deprecated_target_options(architecture: DictConfig) -> None:
    """Rename deprecated target names in the training options that name targets.

    These options use the target names of the dataset config, so they get the same
    renames, as in ``loss: {non_conservative_forces: ...}``. So do the ``outputs``
    and ``inputs`` of extenders, also in the short form
    ``extenders: {tensor_basis: non_conservative_forces}``. ``inherit_heads`` maps
    targets of the dataset config to targets of the checkpoint, so its values only get
    the rename that the checkpoint upgrade applies, ``non_conservative_forces`` to
    ``non_conservative_force``.

    :param architecture: The ``architecture`` section of the training options, updated
        in place.
    """
    for section, name in [
        ("training", "loss"),
        ("training", "fixed_scaling_weights"),
        ("training", "atomic_baseline"),
        ("training", "per_structure_targets"),
        ("model", "num_ensemble_members"),  # LLPR
        ("model", "readout_type"),  # PET
        ("model", "head_type"),  # PET
        ("model", "heads"),  # SOAP-BPNN, SPACE
    ]:
        option = architecture.get(section, {}).get(name)
        if isinstance(option, (DictConfig, ListConfig)):
            _rename_deprecated_target_names(option, f"'{name}' option")

    extenders = architecture.get("training", {}).get("extenders")
    if isinstance(extenders, DictConfig):
        for extender, hypers in extenders.items():
            section = f"'{extender}' extender"
            if not isinstance(hypers, DictConfig):
                extenders[extender] = _rename_target_names(hypers, section)
                continue
            for key in ("outputs", "inputs"):
                if key in hypers:
                    hypers[key] = _rename_target_names(hypers[key], section)

    inherit_heads = (
        architecture.get("training", {}).get("finetune", {}).get("inherit_heads")
    )
    if isinstance(inherit_heads, DictConfig):
        _rename_deprecated_target_names(inherit_heads, "'inherit_heads' option")
        for target, source in inherit_heads.items():
            if (new_source := _new_target_name(source)) != source:
                warnings.warn(
                    f"'{source}' target name is deprecated, please update the input "
                    f"YAML to use '{new_source}' instead in the 'inherit_heads' option",
                    DeprecationWarning,
                    stacklevel=3,
                )
                inherit_heads[target] = new_source
