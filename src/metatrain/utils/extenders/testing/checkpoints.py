from typing import Literal

import pytest
import torch

from metatrain.utils.data import DatasetInfo
from metatrain.utils.io import extender_from_checkpoint

from .extender import ExtenderTests


class CheckpointTests(ExtenderTests):
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("context", ["finetune", "restart", "export"])
    def test_checkpoint_keeps_dtype(
        self,
        hypers: dict,
        dataset_info: DatasetInfo,
        dtype: torch.dtype,
        context: Literal["finetune", "restart", "export"],
    ) -> None:
        """
        Test that loading a checkpoint gives back an extender with the same dtype for
        all its floating point parameters and buffers.

        This test can fail if the extender is re-created with the default dtype when
        loading the checkpoint, and the values in the checkpoint are then copied into
        it (casting them to the default dtype).

        :param hypers: Hyperparameters of the extender.
        :param dataset_info: Dataset information used to create the extender.
        :param dtype: The dtype to convert the extender to before saving it.
        :param context: The context in which to load the generated checkpoint.
        """
        extender = self.extender_cls(hypers, dataset_info).to(dtype)
        loaded = extender_from_checkpoint(extender.get_checkpoint(), context)

        expected = {
            name: tensor.dtype
            for name, tensor in [
                *extender.named_parameters(),
                *extender.named_buffers(),
            ]
            if tensor.is_floating_point()
        }
        actual = {
            name: tensor.dtype
            for name, tensor in [*loaded.named_parameters(), *loaded.named_buffers()]
            if tensor.is_floating_point()
        }
        mismatches = {
            name: f"expected {expected[name]}, got {actual.get(name)}"
            for name in expected
            if actual.get(name) != expected[name]
        }
        assert len(mismatches) == 0, f"dtype changed after loading: {mismatches}"
