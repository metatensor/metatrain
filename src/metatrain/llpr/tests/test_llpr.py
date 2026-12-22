import gzip
import shutil
import subprocess
import urllib.request
from pathlib import Path

import ase.io
import ase.units
import pytest
import torch
from ase.md import VelocityVerlet
from metatomic.torch import ModelEvaluationOptions, ModelOutput, load_atomistic_model
from metatomic_ase import MetatomicCalculator
from omegaconf import OmegaConf

from metatrain.cli.train import train_model
from metatrain.utils.data import DiskDataset
from metatrain.utils.io import model_from_checkpoint
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from . import SPHERICAL_DISK_DATASET_PATH


HERE = Path(__file__).parent


torch.manual_seed(42)


def test_llpr(monkeypatch, tmp_path):
    """
    Tests the functionalities of the LLPRUncertaintyModel from the CLI.
    """

    monkeypatch.chdir(tmp_path)
    shutil.copy(HERE / "qm9_reduced_100.xyz", "qm9_reduced_100.xyz")
    shutil.copy(HERE / "options-pet.yaml", "options-pet.yaml")
    shutil.copy(HERE / "options-llpr.yaml", "options-llpr.yaml")
    shutil.copy(HERE / "options-pet-ft.yaml", "options-pet-ft.yaml")

    # 1. Train a PET model on a subset of the QM7 dataset:
    command = ["mtt", "train", "options-pet.yaml"]
    subprocess.check_call(command)

    # 2. Create the LLPR model, using `mtt train`:
    command = ["mtt", "train", "options-llpr.yaml", "-o", "model-llpr.pt"]
    subprocess.check_call(command)

    # 3. Check that the exported LLPR model from this training run works as intended,
    #    from an ASE calculator:
    for individual_outputs in [True, False]:
        for per_atom in [True, False]:
            check_exported_model_predictions(
                "model-llpr.pt", individual_outputs, per_atom
            )

    # 4. Check that a model exported from the checkpoint also works as intended
    command = ["mtt", "export", "model-llpr.ckpt"]
    subprocess.check_call(command)
    for individual_outputs in [True, False]:
        for per_atom in [True, False]:
            check_exported_model_predictions(
                "model-llpr.pt", individual_outputs, per_atom
            )

    # 5. Check that fine-tuning the PET model works through the LLPR wrapper:
    command = ["mtt", "train", "options-pet-ft.yaml"]
    subprocess.check_call(command)


def test_llpr_spherical_target(monkeypatch, tmp_path):
    """
    Tests the LLPRUncertaintyModel from the CLI on a per-atom spherical target with
    several blocks.
    """

    monkeypatch.chdir(tmp_path)
    shutil.copy(SPHERICAL_DISK_DATASET_PATH, "spherical_disk_dataset.zip")
    shutil.copy(HERE / "options-pet-spherical.yaml", "options-pet-spherical.yaml")
    shutil.copy(HERE / "options-llpr-spherical.yaml", "options-llpr-spherical.yaml")

    subprocess.check_call(["mtt", "train", "options-pet-spherical.yaml"])
    command = ["mtt", "train", "options-llpr-spherical.yaml", "-o", "model-llpr.pt"]
    subprocess.check_call(command)
    subprocess.check_call(["mtt", "export", "model-llpr.ckpt"])

    target = "mtt::electron_density_basis"
    uncertainty = "mtt::aux::electron_density_basis_uncertainty"
    ensemble = "mtt::aux::electron_density_basis_ensemble"
    model = load_atomistic_model("model-llpr.pt")
    dataset = DiskDataset("spherical_disk_dataset.zip")
    systems = [
        get_system_with_neighbor_lists(
            dataset[i]["system"].to(torch.float32), model.requested_neighbor_lists()
        )
        for i in range(len(dataset))
    ]
    outputs = {
        name: ModelOutput(sample_kind="atom")
        for name in (target, uncertainty, ensemble)
    }
    predictions = model(
        systems,
        ModelEvaluationOptions(length_unit="angstrom", outputs=outputs),
        check_consistency=True,
    )

    assert predictions[uncertainty].keys == predictions[target].keys
    assert predictions[ensemble].keys == predictions[target].keys
    for key, block in predictions[target].items():
        uncertainty_block = predictions[uncertainty].block(key)
        assert uncertainty_block.components == block.components
        assert uncertainty_block.properties == block.properties
        assert torch.all(torch.isfinite(uncertainty_block.values))
        # the ensemble members are centered on the prediction
        members = predictions[ensemble].block(key).values
        members = members.reshape(
            block.values.shape[:-1] + (-1,) + block.values.shape[-1:]
        )
        torch.testing.assert_close(members.mean(dim=-2), block.values)


def test_llpr_deprecated_target_name_in_ensembles(monkeypatch, tmp_path):
    """`num_ensemble_members` gets the target rename of the dataset config."""
    monkeypatch.chdir(tmp_path)
    ase.io.write(
        "ethanol.xyz",
        ase.io.read(HERE.parents[3] / "tests/resources/ethanol_reduced_100.xyz", ":10"),
    )
    targets = {
        "energy": {"key": "energy", "unit": "eV", "forces": False},
        "non_conservative_force": {
            "key": "forces",
            "quantity": "force",
            "unit": "eV/A",
            "sample_kind": "atom",
            "type": {"cartesian": {"rank": 1}},
        },
    }
    options = OmegaConf.load(HERE / "options-pet.yaml")
    options["training_set"] = {
        "systems": {"read_from": "ethanol.xyz", "length_unit": "angstrom"},
        "targets": targets,
    }
    options["architecture"]["training"]["batch_size"] = 5
    train_model(options, output="model.pt")

    targets["non_conservative_forces"] = targets.pop("non_conservative_force")
    options = OmegaConf.load(HERE / "options-llpr.yaml")
    options["training_set"] = {
        "systems": {"read_from": "ethanol.xyz", "length_unit": "angstrom"},
        "targets": targets,
    }
    options["architecture"]["model"]["num_ensemble_members"] = {
        "non_conservative_forces": 4
    }
    options["architecture"]["training"]["batch_size"] = 1
    Path("llpr").mkdir()
    match = "'non_conservative_forces' target name is deprecated"
    with pytest.warns(DeprecationWarning, match=match) as record:
        train_model(options, output="model-llpr.pt", checkpoint_dir="llpr")
    message = "instead in the 'num_ensemble_members' option"
    assert any(message in str(w.message) for w in record)

    model = load_atomistic_model("model-llpr.pt")
    assert "mtt::aux::non_conservative_force_ensemble" in model.capabilities().outputs

    # a restart compares `num_ensemble_members` with the hypers in the checkpoint,
    # which use the new name
    Path("llpr-restart").mkdir()
    with pytest.warns(DeprecationWarning, match=match):
        train_model(
            options,
            output="model-llpr-restart.pt",
            checkpoint_dir="llpr-restart",
            restart_from="model-llpr.ckpt",
        )


def test_with_old_llpr_checkpoint(monkeypatch, tmp_path):
    """
    Tests the LLPR wrapper with PET-MAD v1.0.2, which was published using a LLPR
    checkpoint version 1 (before refactoring the LLPR into an architecture).
    """

    monkeypatch.chdir(tmp_path)
    shutil.copy(HERE / "qm9_reduced_100.xyz", "qm9_reduced_100.xyz")
    shutil.copy(HERE / "options-pet-ft.yaml", "options-pet-ft.yaml")

    # 1. Get the PET-MAD model checkpoint (v1.0.2):
    url = "https://huggingface.co/lab-cosmo/pet-mad/resolve/v1.0.2/models/pet-mad-v1.0.2.ckpt"
    urllib.request.urlretrieve(url, "model-llpr.ckpt")

    # 2. Check that the LLPR model exported from the checkpoint works as intended
    command = ["mtt", "export", "model-llpr.ckpt"]
    subprocess.check_call(command)
    for individual_outputs in [True, False]:
        for per_atom in [True, False]:
            check_exported_model_predictions(
                "model-llpr.pt", individual_outputs, per_atom
            )

    # 3. Check that the ASE calculator with the exported model works:
    # (automatically checks LLPR uncertainties)
    calculator = MetatomicCalculator("model-llpr.pt")
    structure = ase.io.read("qm9_reduced_100.xyz")
    structure.calc = calculator
    dyn = VelocityVerlet(structure, 0.5 * ase.units.fs)
    dyn.run(10)
    calculator.run_model(
        structure, {"energy_ensemble": ModelOutput(sample_kind="atom")}
    )

    # 4. Fine-tune the PET-MAD model through the LLPR wrapper:
    command = ["mtt", "train", "options-pet-ft.yaml"]
    subprocess.check_call(command)


def test_old_checkpoint_keeps_its_uncertainties():
    """
    Check the uncertainty and ensemble of a v6 checkpoint against the values given by
    metatrain before LLPR v7.
    """
    with gzip.open(HERE / "checkpoints" / "model-v6_trainer-v7.ckpt.gz") as fd:
        checkpoint = torch.load(fd, weights_only=False)
    model = model_from_checkpoint(checkpoint, "export").eval().export()
    structure = ase.io.read(HERE / "qm9_reduced_100.xyz", index=0)
    outputs = MetatomicCalculator(model).run_model(
        [structure],
        {
            "energy_uncertainty": ModelOutput(sample_kind="system"),
            "energy_ensemble": ModelOutput(sample_kind="system"),
        },
    )
    uncertainty = outputs["energy_uncertainty"].block().values.item()
    ensemble = outputs["energy_ensemble"].block().values.std().item()
    assert uncertainty == pytest.approx(205.73218, rel=1e-5)
    assert ensemble == pytest.approx(167.22754, rel=1e-5)


def check_exported_model_predictions(
    exported_model_path: str,
    individual_outputs: bool,
    per_atom: bool,
    check_uncertainty_and_ensemble_consistency: bool = True,
):
    sample_kind = "atom" if per_atom else "system"
    calc = MetatomicCalculator(exported_model_path)
    structures = ase.io.read("qm9_reduced_100.xyz", ":")
    if individual_outputs:
        predictions = {}
        predictions_energy = calc.run_model(
            structures, {"energy": ModelOutput(sample_kind=sample_kind)}
        )
        predictions_uncertainty = calc.run_model(
            structures, {"energy_uncertainty": ModelOutput(sample_kind=sample_kind)}
        )
        predictions_ensemble = calc.run_model(
            structures,
            {
                "energy_ensemble": ModelOutput(sample_kind=sample_kind),
            },
        )
        predictions = {
            **predictions_energy,
            **predictions_uncertainty,
            **predictions_ensemble,
        }
    else:
        outputs = {
            "energy": ModelOutput(sample_kind=sample_kind),
            "energy_uncertainty": ModelOutput(sample_kind=sample_kind),
            "energy_ensemble": ModelOutput(sample_kind=sample_kind),
        }
        predictions = calc.run_model(structures, outputs)

    if check_uncertainty_and_ensemble_consistency:
        energy = predictions["energy"].block().values
        uncertainty = predictions["energy_uncertainty"].block().values
        ensemble = predictions["energy_ensemble"].block().values
        assert torch.allclose(
            energy, ensemble.mean(dim=1, keepdim=True), atol=1e-4, rtol=1e-5
        )
        # require lower precision for PET-MAD which only has 128 ensemble members
        required_precision = 3e-2 if ensemble.shape[1] < 1000 else 1e-2
        assert torch.allclose(
            uncertainty,
            ensemble.std(dim=1, keepdim=True),
            atol=required_precision,
            rtol=required_precision,
        )


@pytest.mark.parametrize("train_backbone", [True, False])
def test_llpr_ensemble_training(monkeypatch, tmp_path, train_backbone):
    """
    Tests the functionalities of the LLPRUncertaintyModel from the CLI, with ensemble
    training enabled.
    """
    # Note that we will use check_uncertainty_and_ensemble_consistency=False since
    # training the ensemble breaks the consistency between LLPR and its ensemble

    monkeypatch.chdir(tmp_path)
    shutil.copy(HERE / "qm9_reduced_100.xyz", "qm9_reduced_100.xyz")
    shutil.copy(HERE / "options-pet.yaml", "options-pet.yaml")
    options_file_name = (
        "options-llpr-ensemble-training-with-backbone.yaml"
        if train_backbone
        else "options-llpr-ensemble-training.yaml"
    )
    shutil.copy(HERE / options_file_name, options_file_name)
    shutil.copy(HERE / "options-pet-ft.yaml", "options-pet-ft.yaml")

    # 1. Train a PET model on a subset of the QM7 dataset:
    command = ["mtt", "train", "options-pet.yaml"]
    subprocess.check_call(command)

    # 2. Create the LLPR model, using `mtt train`:
    command = ["mtt", "train", options_file_name, "-o", "model-llpr.pt"]
    subprocess.check_call(command)

    # 3. Check that training continuation works:
    command = [
        "mtt",
        "train",
        options_file_name,
        "-o",
        "model-llpr.pt",
        "--restart",
        "auto",
    ]
    subprocess.check_call(command)

    # 4. Check that the exported LLPR model from this training run works as intended,
    #    from an ASE calculator:
    for individual_outputs in [True, False]:
        for per_atom in [True, False]:
            check_exported_model_predictions(
                "model-llpr.pt", individual_outputs, per_atom, False
            )

    # 5. Check that a model exported from the checkpoint also works as intended
    command = ["mtt", "export", "model-llpr.ckpt"]
    subprocess.check_call(command)
    for individual_outputs in [True, False]:
        for per_atom in [True, False]:
            check_exported_model_predictions(
                "model-llpr.pt", individual_outputs, per_atom, False
            )

    # 6. Check that fine-tuning the PET model works through the LLPR wrapper:
    command = ["mtt", "train", "options-pet-ft.yaml"]
    subprocess.check_call(command)
