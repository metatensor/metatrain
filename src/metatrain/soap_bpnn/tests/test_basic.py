import copy
import gzip
from pathlib import Path

import ase.io
import pytest
import torch
from metatomic.torch import ModelOutput, systems_to_torch

from metatrain.utils.architectures import get_default_hypers
from metatrain.utils.io import model_from_checkpoint
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
from metatrain.utils.testing import (
    ArchitectureTests,
    AutogradTests,
    CheckpointTests,
    ExportedTests,
    ExtendersSupportTests,
    InputTests,
    OutputTests,
    TorchscriptTests,
    TrainingTests,
)


class SoapBPNNTests(ArchitectureTests):
    architecture = "soap_bpnn"

    @pytest.fixture
    def minimal_model_hypers(self):
        hypers = get_default_hypers(self.architecture)["model"]
        hypers = copy.deepcopy(hypers)
        hypers["soap"]["max_angular"] = 1
        hypers["soap"]["max_radial"] = 1
        hypers["bpnn"]["num_neurons_per_layer"] = 1
        hypers["bpnn"]["num_hidden_layers"] = 1
        return hypers


class TestInput(InputTests, SoapBPNNTests): ...


class TestOutput(OutputTests, SoapBPNNTests):
    supports_vector_outputs = False
    supports_spherical_outputs = False

    # We need a batch size larger than the number of last layer features
    # in order to test that outputs are linear with respect to the
    # last layer features.
    atoms_per_system = 2
    batch_size = 150

    @pytest.fixture
    def n_features(self):
        return 32

    @pytest.fixture
    def n_last_layer_features(self):
        return 32

    @pytest.fixture
    def single_atom_energy(self):
        return 0.0


class TestExtendersSupport(ExtendersSupportTests, SoapBPNNTests): ...


class TestAutograd(AutogradTests, SoapBPNNTests):
    cuda_nondet_tolerance = 1e-12
    positions = [[0, 0, 0.0], [0.5, 0.5, 0.5]]
    cell_param = 1


class TestTorchscript(TorchscriptTests, SoapBPNNTests):
    supports_spherical_outputs = False
    float_hypers = ["soap.cutoff.radius", "soap.cutoff.width"]

    def test_torchscript_with_identity(self, model_hypers, dataset_info, dtype):
        hypers = copy.deepcopy(model_hypers)
        hypers["bpnn"]["layernorm"] = False
        self.test_torchscript(
            model_hypers=hypers, dataset_info=dataset_info, dtype=dtype
        )


class TestExported(ExportedTests, SoapBPNNTests): ...


class TestTraining(TrainingTests, SoapBPNNTests):
    supports_atomic_basis = False


class TestCheckpoints(CheckpointTests, SoapBPNNTests):
    incompatible_trainer_checkpoints = [
        "checkpoints/model-v1_trainer-v1.ckpt.gz",
        "checkpoints/model-v2_trainer-v1.ckpt.gz",
        "checkpoints/model-v2_trainer-v2.ckpt.gz",
        "checkpoints/model-v3_trainer-v2.ckpt.gz",
        "checkpoints/model-v3_trainer-v3.ckpt.gz",
        "checkpoints/model-v3_trainer-v4.ckpt.gz",
        "checkpoints/model-v4_trainer-v3.ckpt.gz",
        "checkpoints/model-v4_trainer-v4.ckpt.gz",
        "checkpoints/model-v4_trainer-v5.ckpt.gz",
    ]

    def test_legacy_force_checkpoint_gives_the_same_outputs(self):
        """A model trained on main before the rename, with a SOAP-BPNN v10 core and
        scaler and composition model at v2, gives main's outputs under the renamed
        force output.

        SOAP-BPNN has no checkpoint update for the rename, so the core relies on the
        one that ``upgrade_checkpoint`` applies to every upgraded checkpoint. The
        checkpoint was made on main (308bf525, the last commit with SOAP-BPNN v10)
        like ``model_trainer`` makes the reference checkpoints, from the first 10
        frames of ``ethanol_reduced_100.xyz`` with the ``energy`` and
        ``non_conservative_forces`` targets. The expected values are main's output.
        """
        path = "checkpoints/model-v10_trainer-v12_non-conservative-forces.ckpt.gz"
        with gzip.open(path, "rb") as fd:
            checkpoint = torch.load(fd, weights_only=False)
        # The composition model upgraded from v2 keeps float64 weights until the
        # model is moved to its dtype, as export does.
        model = model_from_checkpoint(checkpoint, "export").eval().to(torch.float32)

        frame = ase.io.read(
            Path(__file__).parents[4] / "tests/resources/ethanol_reduced_100.xyz", 0
        )
        system = get_system_with_neighbor_lists(
            systems_to_torch(frame, dtype=torch.float32),
            model.requested_neighbor_lists(),
        )
        outputs = model(
            [system],
            {
                "energy": ModelOutput(),
                "non_conservative_force": ModelOutput(per_atom=True),
            },
        )

        torch.testing.assert_close(
            outputs["energy"].block().values, torch.tensor([[-97074.625]])
        )
        torch.testing.assert_close(
            outputs["non_conservative_force"].block().values[:2, :, 0],
            torch.tensor(
                [
                    [0.50456744, -0.65605205, 0.30756792],
                    [-0.09656954, -0.41118982, -0.41243044],
                ]
            ),
        )
