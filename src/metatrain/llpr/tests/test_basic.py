import copy
import tempfile

import pytest
import torch
from omegaconf import OmegaConf

from metatrain.pet import Trainer as PETTrainer
from metatrain.utils.architectures import get_default_hypers
from metatrain.utils.data import DatasetInfo
from metatrain.utils.hypers import init_with_defaults
from metatrain.utils.loss import LossSpecification
from metatrain.utils.testing import ArchitectureTests, CheckpointTests
from metatrain.utils.testing.input import InputTests


class LLPRTests(ArchitectureTests):
    architecture = "llpr"


class TestInput(InputTests, LLPRTests):
    def test_restart(
        self, minimal_model_hypers: dict, dataset_info: DatasetInfo
    ) -> None:
        pytest.skip("LLPR's restart does not work without a model checkpoint.")


class TestCheckpoints(CheckpointTests, LLPRTests):
    @pytest.fixture
    def model_trainer(
        self, dataset_targets, dataset_path, model_hypers, default_hypers
    ):
        dataset, targets_info, dataset_info = self.get_dataset(
            dataset_targets, dataset_path
        )

        hypers = copy.deepcopy(get_default_hypers("pet"))

        pet_model_hypers = hypers["model"]
        pet_model_hypers["d_pet"] = 1
        pet_model_hypers["d_head"] = 1
        pet_model_hypers["d_node"] = 1
        pet_model_hypers["d_feedforward"] = 1
        pet_model_hypers["num_heads"] = 1
        pet_model_hypers["num_attention_layers"] = 1
        pet_model_hypers["num_gnn_layers"] = 1

        hypers = copy.deepcopy(hypers)
        hypers["training"]["num_epochs"] = 1
        loss_hypers = OmegaConf.create(
            {k: init_with_defaults(LossSpecification) for k in dataset_targets}
        )
        loss_hypers = OmegaConf.to_container(loss_hypers, resolve=True)
        hypers["training"]["loss"] = loss_hypers

        trainer = PETTrainer(hypers["training"])
        model = trainer.setup(pet_model_hypers, dataset_info)

        trainer.train(
            model,
            dtype=model.core.__supported_dtypes__[0],
            devices=[torch.device("cpu")],
            train_datasets=[dataset],
            val_datasets=[dataset],
            checkpoint_dir="",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer.save_checkpoint(model, f"{tmpdir}/pet_checkpoint.ckpt")

            # train LLPR model
            model_hypers = copy.deepcopy(model_hypers)
            model_hypers["num_ensemble_members"] = {"energy": 8}

            hypers = copy.deepcopy(default_hypers)
            hypers["training"]["model_checkpoint"] = f"{tmpdir}/pet_checkpoint.ckpt"

            trainer = self.trainer_cls(hypers["training"])
            model = trainer.setup(model_hypers, dataset_info)
            trainer.train(
                model,
                dtype=model.core.__supported_dtypes__[0],
                devices=[torch.device("cpu")],
                train_datasets=[dataset],
                val_datasets=[dataset],
                checkpoint_dir="",
            )

        return model, trainer

    @pytest.mark.parametrize("context", ["restart", "export"])
    def test_checkpoint_keeps_dtype(self, context, dtype, model_trainer):
        """Override parent test: loading an LLPR checkpoint with
        ``context="finetune"`` returns the wrapped model instead of the LLPR model,
        so the parameters can not be compared."""
        super().test_checkpoint_keeps_dtype(context, dtype, model_trainer)
