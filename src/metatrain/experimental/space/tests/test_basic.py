import copy
import gzip
from pathlib import Path
from typing import Any

import ase.io
import pytest
import torch
from metatomic.torch import ModelOutput, System, systems_to_torch

from metatrain.utils.architectures import get_default_hypers
from metatrain.utils.data import DatasetInfo
from metatrain.utils.io import model_from_checkpoint
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
from metatrain.utils.testing import (
    ArchitectureTests,
    CheckpointTests,
    ExtendersSupportTests,
    InputTests,
    OutputTests,
    TorchscriptTests,
)


class SPACETests(ArchitectureTests):
    architecture = "experimental.space"

    @pytest.fixture(params=[0, 1, 2])
    def o3_lambda(self, request: pytest.FixtureRequest) -> int:
        return request.param

    @pytest.fixture
    def minimal_model_hypers(self):
        hypers = get_default_hypers(self.architecture)["model"]
        hypers = copy.deepcopy(hypers)
        hypers["num_element_channels"] = 4
        return hypers


class TestInput(InputTests, SPACETests): ...


class TestOutput(OutputTests, SPACETests):
    is_equivariant_reflections = False
    equivariance_error_tolerance = 1e-4  # due to many layers in the default hypers
    supports_spherical_atomic_basis_outputs = False
    supports_spherical_rank2_outputs = False

    # We need a batch size larger than the number of last layer features
    # in order to test that outputs are linear with respect to the
    # last layer features.
    batch_size = 34
    atoms_per_system = 2

    @pytest.fixture
    def model_hypers(
        self,
    ) -> dict:
        """Model hypers that make sure the last layer features are
        not so large.

        :param mace_init_mode: How to initialize the MACE model.
        :return: Hyperparameters for the model.
        """
        defaults = get_default_hypers(self.architecture)["model"]
        defaults["num_element_channels"] = 16
        return defaults


class TestExtendersSupport(ExtendersSupportTests, SPACETests): ...


class TestTorchscript(TorchscriptTests, SPACETests):
    float_hypers = [
        "cutoff",
        "cutoff_width",
        "initial_scaling",
        "message_scaling",
        "final_scaling",
        "radial_basis.max_eigenvalue",
        "radial_basis.element_scale",
    ]

    def test_torchscript(
        self, model_hypers: dict, dataset_info: DatasetInfo, dtype: Any
    ) -> None:
        model = self.model_cls(model_hypers, dataset_info)
        system = System(
            types=torch.tensor([6, 1, 8, 7]),
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]]
            ),
            cell=torch.zeros(3, 3),
            pbc=torch.tensor([False, False, False]),
        )
        system = get_system_with_neighbor_lists(
            system, model.requested_neighbor_lists()
        )

        model.module = model.fake_gradient_model
        del model.gradient_model
        del model.fake_gradient_model

        model = torch.jit.script(model)
        model(
            [system],
            {name: ModelOutput(sample_kind="atom") for name in model.outputs},
        )

    def test_torchscript_save_load(
        self, tmpdir: Any, model_hypers: dict, dataset_info: DatasetInfo
    ) -> None:
        """Tests that the model can be jitted, saved and loaded.

        :param tmpdir: Temporary directory where to save the
          model.
        :param model_hypers: Hyperparameters to initialize the model.
        :param dataset_info: Dataset to initialize the model.
        """

        model = self.model_cls(model_hypers, dataset_info)

        model.module = model.fake_gradient_model
        del model.gradient_model
        del model.fake_gradient_model

        with tmpdir.as_cwd():
            torch.jit.save(torch.jit.script(model), "model.pt")
            torch.jit.load("model.pt")

    def test_torchscript_integers(
        self, model_hypers: dict, dataset_info: DatasetInfo
    ) -> None:
        """Tests that the model can be jitted when some float
        parameters are instead supplied as integers.

        :param model_hypers: Hyperparameters to initialize the model.
        :param dataset_info: Dataset to initialize the model.
        """

        new_hypers = copy.deepcopy(model_hypers)
        for hyper in self.float_hypers:
            nested_key = hyper.split(".")
            sub_dict = new_hypers
            for key in nested_key[:-1]:
                sub_dict = sub_dict[key]
            sub_dict[nested_key[-1]] = int(sub_dict[nested_key[-1]])
        new_hypers["radial_basis"]["element_scale"] = 1

        model = self.model_cls(new_hypers, dataset_info)

        system = System(
            types=torch.tensor([6, 1, 8, 7]),
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]]
            ),
            cell=torch.zeros(3, 3),
            pbc=torch.tensor([False, False, False]),
        )
        system = get_system_with_neighbor_lists(
            system, model.requested_neighbor_lists()
        )

        model.module = model.fake_gradient_model
        del model.gradient_model
        del model.fake_gradient_model

        model = torch.jit.script(model)
        model(
            [system],
            {name: ModelOutput(sample_kind="atom") for name in model.outputs},
        )

    def test_torchscript_dtypechange(
        self, model_hypers: dict, dataset_info: DatasetInfo, dtype: torch.dtype
    ) -> None:
        pass


class TestCheckpoints(CheckpointTests, SPACETests):
    @pytest.fixture
    def minimal_model_hypers(self):
        hypers = get_default_hypers(self.architecture)["model"]
        hypers = copy.deepcopy(hypers)
        hypers["num_element_channels"] = 1
        hypers["num_gnn_layers"] = 1
        hypers["num_tensor_products"] = 1
        hypers["tensor_product_expansion_ratio"] = 1
        hypers["radial_basis"]["max_eigenvalue"] = 15.0
        hypers["radial_basis"]["mlp_expansion_ratio"] = 1
        hypers["radial_basis"]["mlp_depth"] = 2
        hypers["mlp_head_expansion_ratio"] = 1
        return hypers

    def test_legacy_force_checkpoint_gives_the_same_outputs(self):
        """A model trained on main before the rename, with a SPACE v4 core and scaler
        and composition model at v2, gives main's outputs under the renamed force
        output.

        SPACE has no checkpoint update for the rename, so the core relies on the one
        that ``upgrade_checkpoint`` applies to every upgraded checkpoint. The
        checkpoint was made on main (308bf525, the last commit with SPACE v4) like
        ``model_trainer`` makes the reference checkpoints, from the first 10 frames of
        ``ethanol_reduced_100.xyz`` with the ``energy`` and
        ``non_conservative_forces`` targets. The expected values are main's output.
        """
        path = "checkpoints/model-v4_trainer-v4_non-conservative-forces.ckpt.gz"
        with gzip.open(path, "rb") as fd:
            checkpoint = torch.load(fd, weights_only=False)
        # The composition model upgraded from v2 keeps float64 weights until the
        # model is moved to its dtype, as export does.
        model = model_from_checkpoint(checkpoint, "export").eval().to(torch.float32)

        frame = ase.io.read(
            Path(__file__).parents[5] / "tests/resources/ethanol_reduced_100.xyz", 0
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
            outputs["energy"].block().values, torch.tensor([[-97074.8046875]])
        )
        torch.testing.assert_close(
            outputs["non_conservative_force"].block().values[:2, :, 0],
            torch.tensor(
                [
                    [0.01230135, -0.03478777, 0.03675311],
                    [-0.03413862, -0.02416602, -0.03273427],
                ]
            ),
        )
