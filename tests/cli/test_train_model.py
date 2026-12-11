import copy
import glob
import gzip
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import ase.build
import ase.io
import numpy as np
import pytest
import torch
from ase.calculators.emt import EMT
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import NeighborListOptions, systems_to_torch
from omegaconf import OmegaConf

import metatrain.soap_bpnn
from metatrain import RANDOM_SEED
from metatrain.cli.train import _process_restart_from
from metatrain.cli.train import train_model as raw_train_model
from metatrain.utils.data import build_train_dataloaders, build_val_dataloaders
from metatrain.utils.data.readers.ase import read
from metatrain.utils.data.writers import DiskDatasetWriter
from metatrain.utils.errors import ArchitectureError
from metatrain.utils.logging import ROOT_LOGGER, setup_logging
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
from metatrain.utils.pydantic import MetatrainValidationError
from metatrain.utils.testing._utils import WANDB_AVAILABLE
from metatrain.utils.wrapper import MetatrainModel

from ..conftest import (
    DATASET_PATH_CARBON,
    DATASET_PATH_DOS,
    DATASET_PATH_ETHANOL,
    DATASET_PATH_QM7X,
    DATASET_PATH_QM9,
    DATASET_PATH_SPHERICAL,
    OPTIONS_EXTRA_DATA_PATH,
    OPTIONS_PATH,
    OPTIONS_PET_PATH,
    OPTIONS_SPHERICAL_PATH,
    RESOURCES_PATH,
)
from .dump_spherical_targets import dump_spherical_targets


@pytest.fixture(scope="function")
def options():
    return OmegaConf.load(OPTIONS_PATH)


@pytest.fixture(scope="function")
def options_pet():
    return OmegaConf.load(OPTIONS_PET_PATH)


@pytest.fixture(scope="function")
def options_extra():
    return OmegaConf.load(OPTIONS_EXTRA_DATA_PATH)


@pytest.fixture(scope="function")
def options_spherical():
    return OmegaConf.load(OPTIONS_SPHERICAL_PATH)


def train_model(*args, **kwargs):
    with setup_logging(ROOT_LOGGER, log_file=None, level=logging.INFO):
        return raw_train_model(*args, **kwargs)


@pytest.mark.parametrize("output", [None, "mymodel.pt"])
def test_train(capfd, monkeypatch, tmp_path, output):
    """Test that training via the training cli runs without an error raise."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")
    shutil.copy(OPTIONS_PATH, "options.yaml")

    command = ["mtt", "train", "options.yaml"]

    if output is not None:
        command += ["-o", output]
    else:
        output = "model.pt"

    subprocess.check_call(command)
    assert Path(output).is_file()

    # Test if restart_options.yaml file is written
    restart_glob = glob.glob("outputs/*/*/options_restart.yaml")
    assert len(restart_glob) == 1

    # Open restart options an check that default parameters are overwritten
    restart_options = OmegaConf.load(restart_glob[0])
    assert restart_options["architecture"]["training"]["num_epochs"] == 1

    # Test if logfile is written
    log_glob = glob.glob("outputs/*/*/train.log")
    assert len(log_glob) == 1

    model_name = "mymodel" if output == "mymodel.pt" else "model"

    # Test if the model is saved (both .pt and .ckpt)
    pt_glob = glob.glob(f"{model_name}.pt")
    assert len(pt_glob) == 1
    ckpt_glob = glob.glob(f"{model_name}.ckpt")
    assert len(ckpt_glob) == 1

    # Test if they are also saved to the outputs/ directory
    pt_glob = glob.glob(f"outputs/*/*/{model_name}.pt")
    assert len(pt_glob) == 1
    ckpt_glob = glob.glob(f"outputs/*/*/{model_name}.ckpt")
    assert len(ckpt_glob) == 1

    # Test if extensions are saved
    extensions_glob = glob.glob("extensions/")
    assert len(extensions_glob) == 1

    # Test if training indices are saved
    for subset in ["training", "validation", "test"]:
        subset_glob = glob.glob(f"outputs/*/*/indices/{subset}.txt")
        assert len(subset_glob) == 1

    # Open the log file and check if the logging is correct
    with open(log_glob[0], encoding="utf-8") as f:
        file_log = f.read()

    stdout_log = capfd.readouterr().out.replace("\r\n", "\n")

    assert file_log == stdout_log

    assert stdout_log.count("This log is also available") == 1  # only once
    assert "Running training for 'soap_bpnn' architecture"
    assert re.search(r"Random seed of this run is [1-9]\d*", stdout_log)
    assert re.search(
        r"The model has (\d+(?:\.\d+)?[KMBT]?) parameters \(actual number: (\d+)\)",
        stdout_log,
    )
    assert "Training dataset:" in stdout_log
    assert "Validation dataset:" in stdout_log
    assert "Test dataset:" in stdout_log
    assert "50 structures" in stdout_log
    assert "mean " in stdout_log
    assert "std " in stdout_log
    assert "[INFO]" in stdout_log
    assert stdout_log.count("Epoch:    0") == 1
    assert re.search(r"Using best model from epoch \d+", stdout_log)
    assert "loss" in stdout_log
    assert "validation" in stdout_log
    assert "train" in stdout_log
    assert "energy" in stdout_log
    assert "with index" not in stdout_log  # index only printed for more than 1 dataset
    assert "Running final evaluation with batch size 5" in stdout_log
    assert "Atomic types" in stdout_log
    assert "Model defined for atomic types" in stdout_log
    assert "Starting training from scratch" in stdout_log

    output_dir = Path(restart_glob[0]).parent.absolute().resolve()
    cur_dir = Path.cwd().absolute().resolve()

    assert f"Restart options: {output_dir / 'options_restart.yaml'}" in stdout_log
    assert f"Intermediate checkpoints (if available): {output_dir}" in stdout_log
    assert (
        f"Final checkpoint: {cur_dir / Path(output).with_suffix('.ckpt')}" in stdout_log
    )
    assert f"Exported model: {cur_dir / output}" in stdout_log
    assert f"Extensions path: {cur_dir / 'extensions'}" in stdout_log

    # Open the CSV log file and check if the logging is correct
    csv_glob = glob.glob("outputs/*/*/train.csv")
    assert len(csv_glob) == 1

    with open(csv_glob[0]) as f:
        csv_log = f.read()

    assert "Epoch" in csv_log


@pytest.mark.parametrize(
    "overrides",
    [
        ["architecture.training.num_epochs=2"],
        ["architecture.training.num_epochs=2", "architecture.training.batch_size=3"],
    ],
)
def test_command_line_override(monkeypatch, tmp_path, overrides):
    """Test that training options can be overwritten from the command line."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")
    shutil.copy(OPTIONS_PATH, "options.yaml")

    command = ["mtt", "train", "options.yaml"]
    for override in overrides:
        command += ["-r", override]

    subprocess.check_call(command)

    restart_glob = glob.glob("outputs/*/*/options_restart.yaml")
    assert len(restart_glob) == 1

    restart_options = OmegaConf.load(restart_glob[0])
    assert restart_options["architecture"]["training"]["num_epochs"] == 2

    if len(overrides) == 2:
        assert restart_options["architecture"]["training"]["batch_size"] == 3


def test_train_from_options_restart_yaml(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # run training with original options
    options = OmegaConf.load(OPTIONS_PATH)
    train_model(options)

    # run training with options_restart.yaml
    os.mkdir("outputs/")
    options_restart = OmegaConf.load("options_restart.yaml")
    train_model(options_restart, checkpoint_dir="outputs/")


def test_train_unknown_arch_options(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options_str = """
    architecture:
        name: soap_bpnn
        training:
            batch_size: 2
            num_epoch: 1

    training_set:
        systems:
            read_from: qm9_reduced_100.xyz
            length_unit: angstrom
        targets:
            energy:
                key: U0
                unit: eV

    test_set: 0.5
    validation_set: 0.1
    """
    options = OmegaConf.create(options_str)

    match = r"Unrecognized option 'num_epoch' for training hyperparameters"
    with pytest.raises(MetatrainValidationError, match=match):
        train_model(options)


@pytest.mark.parametrize("n_datasets", [1, 2])
@pytest.mark.parametrize("test_set_file", (True, False))
@pytest.mark.parametrize("validation_set_file", (True, False))
def test_train_explicit_validation_test(
    monkeypatch,
    tmp_path,
    caplog,
    n_datasets,
    test_set_file,
    validation_set_file,
    options,
):
    """Test that training via the training cli runs without an error raise
    also when the validation and test sets are provided explicitly."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)

    systems = read(DATASET_PATH_QM9, ":")

    ase.io.write("qm9_reduced_100.xyz", systems[:50])

    options["training_set"] = OmegaConf.create(n_datasets * [options["training_set"]])

    if validation_set_file:
        ase.io.write("validation.xyz", systems[50:80])
        options["validation_set"] = options["training_set"][0].copy()
        options["validation_set"]["systems"]["read_from"] = "validation.xyz"
        options["validation_set"] = OmegaConf.create(
            n_datasets * [options["validation_set"]]
        )

    if test_set_file:
        ase.io.write("test.xyz", systems[80:])
        options["test_set"] = options["training_set"][0].copy()
        options["test_set"]["systems"]["read_from"] = "test.xyz"
        options["test_set"] = OmegaConf.create(n_datasets * [options["test_set"]])

    train_model(options)

    # Test log messages which are written to STDOUT
    log = caplog.text
    for set_type in ["training", "test", "validation"]:
        for i in range(n_datasets):
            if n_datasets == 1:
                extra_log_message = ""
            else:
                extra_log_message = f" with index {i}"

            assert f"Evaluating {set_type} dataset{extra_log_message}" in log

    assert Path("model.pt").is_file()


def test_train_multiple_datasets(monkeypatch, tmp_path, options):
    """Test that training via the training cli runs without an error raise
    also when learning on two different datasets."""
    monkeypatch.chdir(tmp_path)

    systems_qm9 = ase.io.read(DATASET_PATH_QM9, ":")
    systems_ethanol = ase.io.read(DATASET_PATH_ETHANOL, ":")

    ase.io.write("qm9_reduced_100.xyz", systems_qm9[:50])
    ase.io.write("ethanol_reduced_100.xyz", systems_ethanol[:50])

    options["training_set"] = OmegaConf.create(2 * [options["training_set"]])
    options["training_set"][1]["systems"]["read_from"] = "ethanol_reduced_100.xyz"
    options["training_set"][1]["targets"]["energy"]["key"] = "energy"
    options["training_set"][0]["targets"].pop("energy")
    options["training_set"][0]["targets"]["mtt::U0"] = OmegaConf.create(
        {"key": "U0", "unit": "eV"}
    )

    train_model(options)


def test_train_two_datasets_two_forces(monkeypatch, tmp_path, options):
    """Test that training via the training cli runs without an error raise
    when learning on two different datasets, both with forces."""
    monkeypatch.chdir(tmp_path)

    systems_ethanol = ase.io.read(DATASET_PATH_ETHANOL, ":")
    ase.io.write("ethanol_reduced_100.xyz", systems_ethanol[:50])

    options["training_set"] = OmegaConf.create(2 * [options["training_set"]])
    options["training_set"][0]["systems"]["read_from"] = "ethanol_reduced_100.xyz"
    options["training_set"][0]["targets"]["energy"]["key"] = "energy"
    options["training_set"][1]["systems"]["read_from"] = "ethanol_reduced_100.xyz"
    options["training_set"][1]["targets"]["mtt::another-energy"] = options[
        "training_set"
    ][1]["targets"].pop("energy")
    options["training_set"][1]["targets"]["mtt::another-energy"]["key"] = "energy"

    options["training_set"][0]["targets"]["energy"]["forces"] = True
    options["training_set"][1]["targets"]["mtt::another-energy"]["forces"] = True

    train_model(options)


def test_train_single_dataset_two_forces(monkeypatch, tmp_path, options):
    """Test that training via the training cli runs without an error raise
    when learning on two different datasets, both with forces."""
    monkeypatch.chdir(tmp_path)

    systems_ethanol = ase.io.read(DATASET_PATH_ETHANOL, ":")
    ase.io.write("ethanol_reduced_100.xyz", systems_ethanol[:50])

    options["training_set"]["systems"]["read_from"] = "ethanol_reduced_100.xyz"
    options["training_set"]["targets"]["energy"]["key"] = "energy"
    options["training_set"]["targets"]["mtt::another-energy"] = copy.deepcopy(
        options["training_set"]["targets"]["energy"]
    )

    options["training_set"]["targets"]["energy"]["forces"] = True
    options["training_set"]["targets"]["mtt::another-energy"]["forces"] = True

    train_model(options)


def test_train_with_zbl(monkeypatch, tmp_path, options):
    """Test that training works with a ZBL baseline."""
    monkeypatch.chdir(tmp_path)

    systems_qm9 = ase.io.read(DATASET_PATH_QM9, ":")
    ase.io.write("qm9_reduced_100.xyz", systems_qm9[:50])
    options["architecture"]["model"]["zbl"] = True
    train_model(options)


def test_empty_training_set(monkeypatch, tmp_path, options):
    """Test that an error is raised if no training set is provided."""
    monkeypatch.chdir(tmp_path)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["validation_set"] = 0.6
    options["test_set"] = 0.4

    with pytest.raises(
        ValueError, match="Fraction of the train set is smaller or equal to 0!"
    ):
        train_model(options)


def test_empty_validation_set(monkeypatch, tmp_path, options):
    """Test that an error is raised if no training set is provided."""
    monkeypatch.chdir(tmp_path)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["validation_set"] = 0.0
    options["test_set"] = 0.4

    match = "Requested dataset of zero length. This dataset will be empty."
    with pytest.warns(UserWarning, match=match):
        train_model(options)


@pytest.mark.parametrize("split", [-0.1, 1.1])
def test_wrong_test_split_size(split, monkeypatch, tmp_path, options):
    """Test that an error is raised if the test split has the wrong size"""
    monkeypatch.chdir(tmp_path)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["validation_set"] = 0.1
    options["test_set"] = split

    if split > 1:
        match = r"Input should be less than 1"
    if split < 0:
        match = r"Input should be greater than or equal to 0"

    with pytest.raises(MetatrainValidationError, match=match):
        train_model(options)


@pytest.mark.parametrize("split", [-0.1, 1.1])
def test_wrong_validation_split_size(split, monkeypatch, tmp_path, options):
    """Test that an error is raised if the validation split has the wrong size"""
    monkeypatch.chdir(tmp_path)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["validation_set"] = split
    options["test_set"] = 0.1

    if split > 1:
        match = r"Input should be less than 1"
    if split <= 0:
        match = r"Input should be greater than or equal to 0"

    with pytest.raises(MetatrainValidationError, match=match):
        train_model(options)


def test_empty_test_set(caplog, monkeypatch, tmp_path, options):
    """Test that NO error is raised if no test set is provided."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["validation_set"] = 0.4
    options["test_set"] = 0.0

    match = "Requested dataset of zero length. This dataset will be empty."
    with pytest.warns(UserWarning, match=match):
        train_model(options)

    # check if the logging is correct
    assert "This dataset is empty. No evaluation" in caplog.text


def test_default_test_set(caplog, monkeypatch, tmp_path, options):
    """Test that test_set defaults to 0.0 when omitted."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["validation_set"] = 0.4
    # Remove test_set from options to test default behavior
    if "test_set" in options:
        del options["test_set"]

    match = "Requested dataset of zero length. This dataset will be empty."
    with pytest.warns(UserWarning, match=match):
        train_model(options)

    # check if the logging is correct
    assert "This dataset is empty. No evaluation" in caplog.text


def test_integer_validation_test_set_size(caplog, monkeypatch, tmp_path, options):
    """Test that integer values (e.g., 0 instead of 0.0) work for
    validation/test set."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # Use integer 0 instead of float 0.0
    options["validation_set"] = 0
    options["test_set"] = 0

    match = "Requested dataset of zero length. This dataset will be empty."
    with pytest.warns(UserWarning, match=match):
        train_model(options)

    # check if the logging is correct
    assert "This dataset is empty. No evaluation" in caplog.text


@pytest.mark.parametrize(
    "test_set_file, validation_set_file", [(True, False), (False, True)]
)
def test_unit_check_is_performed(
    monkeypatch,
    tmp_path,
    test_set_file,
    validation_set_file,
    options,
):
    """Test that error is raised if units are inconsistent between the datasets."""
    monkeypatch.chdir(tmp_path)

    systems = read(DATASET_PATH_QM9, ":")

    ase.io.write("qm9_reduced_100.xyz", systems[:50])

    if validation_set_file:
        ase.io.write("test.xyz", systems[50:80])
        options["validation_set"] = options["training_set"].copy()
        options["validation_set"]["systems"]["read_from"] = "test.xyz"
        options["validation_set"]["systems"]["length_unit"] = "foo"

    if test_set_file:
        ase.io.write("validation.xyz", systems[80:])
        options["test_set"] = options["training_set"].copy()
        options["test_set"]["systems"]["read_from"] = "validation.xyz"
        options["test_set"]["systems"]["length_unit"] = "foo"

    with pytest.raises(ValueError, match="`length_unit`s are inconsistent"):
        train_model(options)


@pytest.mark.parametrize(
    "test_set_file, validation_set_file", [(True, False), (False, True)]
)
def test_inconsistent_number_of_datasets(
    monkeypatch, tmp_path, test_set_file, validation_set_file, options
):
    """Test that error is raised in inconsistent number datasets are provided.

    i.e one train dataset but two validation datasets. Same for the test dataset."""
    monkeypatch.chdir(tmp_path)

    systems = read(DATASET_PATH_QM9, ":")

    ase.io.write("qm9_reduced_100.xyz", systems[:50])

    if validation_set_file:
        ase.io.write("validation.xyz", systems[50:80])
        options["validation_set"] = options["training_set"].copy()
        options["validation_set"]["systems"]["read_from"] = "validation.xyz"
        options["validation_set"] = OmegaConf.create(2 * [options["validation_set"]])

    if test_set_file:
        ase.io.write("test.xyz", systems[80:])
        options["test_set"] = options["training_set"].copy()
        options["test_set"]["systems"]["read_from"] = "test.xyz"
        options["test_set"] = OmegaConf.create(2 * [options["test_set"]])

    with pytest.raises(ValueError, match="different size than the training datatset"):
        train_model(options)


@pytest.mark.parametrize(
    "training_set_file, test_set_file, validation_set_file",
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_inconsistencies_within_list_datasets(
    monkeypatch,
    tmp_path,
    training_set_file,
    test_set_file,
    validation_set_file,
    options,
):
    """Test error raise if inconsistency within one datasets config present."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    ref_dataset_conf = OmegaConf.create(2 * [options["training_set"]])
    broken_dataset_conf = ref_dataset_conf.copy()
    broken_dataset_conf[0]["systems"]["length_unit"] = "foo"
    broken_dataset_conf[1]["systems"]["length_unit"] = "bar"

    options["training_set"] = ref_dataset_conf
    options["validation_set"] = ref_dataset_conf
    options["test_set"] = ref_dataset_conf

    if training_set_file:
        options["training_set"] = broken_dataset_conf
    if test_set_file:
        options["test_set"] = broken_dataset_conf
    if validation_set_file:
        options["validation_set"] = broken_dataset_conf

    with pytest.raises(ValueError, match="`length_unit`s are inconsistent"):
        train_model(options)


@pytest.mark.parametrize(
    "break_target, break_extra",
    [(True, False), (False, True), (False, False)],
)
def test_conflicting_info_between_training_sets(
    monkeypatch,
    tmp_path,
    break_target,
    break_extra,
    options_extra,
):
    """
    Test that train_model raises ValueError if either the target-info dicts or the
    extra-data dicts disagree between two entries in options_extra['training_set']
    """
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    ref_dataset_conf = OmegaConf.create(2 * [options_extra["training_set"]])
    broken_dataset_conf = ref_dataset_conf.copy()

    options_extra["training_set"] = ref_dataset_conf
    options_extra["validation_set"] = ref_dataset_conf
    options_extra["test_set"] = ref_dataset_conf

    if break_target:
        broken_dataset_conf[0]["targets"]["energy"]["quantity"] = "foo"
        broken_dataset_conf[1]["targets"]["energy"]["quantity"] = "bar"
        options_extra["training_set"] = broken_dataset_conf
        msg = (
            r"(?s)"  # now "." matches newlines
            r"Target information for key energy differs between training sets\.\s*"
            r"Got TargetInfo\(layout=.*?"
            r"and TargetInfo\(layout=.*?\)\."
        )
        with pytest.raises(ValueError, match=msg):
            train_model(options_extra)
    elif break_extra:
        broken_dataset_conf[0]["extra_data"]["extra"]["quantity"] = "foo"
        broken_dataset_conf[1]["extra_data"]["extra"]["quantity"] = "bar"
        options_extra["training_set"] = broken_dataset_conf
        msg = (
            r"(?s)"  # now "." matches newlines
            r"Extra data information for key extra differs between training sets\.\s*"
            r"Got TargetInfo\(layout=.*?"
            r"and TargetInfo\(layout=.*?\)\."
        )
        with pytest.raises(ValueError, match=msg):
            train_model(options_extra)
    else:
        # no exception should be raised
        train_model(options_extra)


@pytest.mark.parametrize(
    "same_name",
    [True, False],
)
def test_same_name_targets_extra_data(
    monkeypatch,
    tmp_path,
    same_name,
    options_extra,
):
    """
    Test that train_model raises ValueError if the same name is used for
    targets and extra_data in the same training set.
    """
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    ref_dataset_conf = OmegaConf.create(options_extra["training_set"])
    broken_dataset_conf = ref_dataset_conf.copy()

    options_extra["training_set"] = ref_dataset_conf
    options_extra["validation_set"] = ref_dataset_conf
    options_extra["test_set"] = ref_dataset_conf

    if same_name:
        broken_dataset_conf["extra_data"]["energy"] = broken_dataset_conf["extra_data"][
            "extra"
        ]
        options_extra["training_set"] = broken_dataset_conf
        msg = (
            "Extra data keys {'energy'} overlap with target keys. "
            "Please use unique keys for targets and extra data."
        )
        with pytest.raises(ValueError, match=msg):
            train_model(options_extra)
    else:
        # no exception should be raised
        train_model(options_extra)


def test_no_final_eval(caplog, monkeypatch, tmp_path, options):
    """Tests that the final evaluation can be disabled."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["final_eval"] = False

    train_model(options)

    log_text = caplog.text
    assert "Skipping final evaluation." in log_text
    assert "Evaluating training dataset" not in log_text
    assert Path("model.pt").exists()


def test_no_print_stats(caplog, monkeypatch, tmp_path, options):
    """Tests that the dataset statistics can be disabled."""
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)

    systems_qm9 = ase.io.read(DATASET_PATH_QM9, ":")

    options = copy.deepcopy(options)

    ase.io.write("qm9_reduced_100.xyz", systems_qm9[:2])

    options["architecture"]["training"]["num_epochs"] = 1
    options["architecture"]["training"]["batch_size"] = 2
    options["validation_set"] = {"indices": [0, 1]}
    options["test_set"] = {"indices": [0, 1]}
    options["print_stats"] = False

    train_model(options)

    log_text = caplog.text
    assert "Skipping dataset statistics." in log_text


def test_restart(options, monkeypatch, tmp_path, MODEL_PATH_64_BIT):
    """Test that continuing training from a checkpoint runs without an error raise."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    train_model(options, restart_from=MODEL_PATH_64_BIT.with_suffix(".ckpt"))


def test_finetune(options_pet, caplog, monkeypatch, tmp_path, MODEL_PATH_PET):
    monkeypatch.chdir(tmp_path)

    ckpt_path = MODEL_PATH_PET.with_suffix(".ckpt")

    options_pet["architecture"]["training"]["finetune"] = {
        "method": "heads",
        "read_from": str(ckpt_path),
        "config": {
            "head_modules": ["node_heads", "edge_heads"],
            "last_layer_modules": [
                "node_last_layers",
                "edge_last_layers",
            ],
        },
        "inherit_heads": {},
    }
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    caplog.set_level(logging.INFO)
    train_model(options_pet)

    assert f"Starting finetuning from '{ckpt_path}'" in caplog.text


def test_transfer_learn(options_pet, caplog, monkeypatch, tmp_path, MODEL_PATH_PET):
    monkeypatch.chdir(tmp_path)

    ckpt_path = MODEL_PATH_PET.with_suffix(".ckpt")

    options_pet_transfer_learn = copy.deepcopy(options_pet)
    options_pet_transfer_learn["architecture"]["training"]["finetune"] = {
        "method": "heads",
        "read_from": str(ckpt_path),
        "config": {
            "head_modules": ["node_heads", "edge_heads"],
            "last_layer_modules": [
                "node_last_layers",
                "edge_last_layers",
            ],
        },
        "inherit_heads": {},
    }
    options_pet_transfer_learn["training_set"]["targets"]["mtt::energy"] = (
        options_pet_transfer_learn["training_set"]["targets"].pop("energy")
    )
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    caplog.set_level(logging.INFO)
    train_model(options_pet_transfer_learn)

    assert f"Starting finetuning from '{ckpt_path}'" in caplog.text


def test_transfer_learn_with_forces(
    options_pet, caplog, monkeypatch, tmp_path, MODEL_PATH_PET
):
    monkeypatch.chdir(tmp_path)

    ckpt_path = MODEL_PATH_PET.with_suffix(".ckpt")

    options_pet_transfer_learn = copy.deepcopy(options_pet)
    options_pet_transfer_learn["architecture"]["training"]["finetune"] = {
        "method": "heads",
        "read_from": str(ckpt_path),
        "config": {
            "head_modules": ["node_heads", "edge_heads"],
            "last_layer_modules": [
                "node_last_layers",
                "edge_last_layers",
            ],
        },
        "inherit_heads": {},
    }
    options_pet_transfer_learn["training_set"]["systems"]["read_from"] = (
        "ethanol_reduced_100.xyz"
    )
    options_pet_transfer_learn["training_set"]["targets"]["mtt::energy"] = (
        options_pet_transfer_learn["training_set"]["targets"].pop("energy")
    )
    options_pet_transfer_learn["training_set"]["targets"]["mtt::energy"]["key"] = (
        "energy"
    )
    options_pet_transfer_learn["training_set"]["targets"]["mtt::energy"]["forces"] = {
        "key": "forces",
    }
    shutil.copy(DATASET_PATH_ETHANOL, "ethanol_reduced_100.xyz")

    caplog.set_level(logging.INFO)
    train_model(options_pet_transfer_learn)

    assert f"Starting finetuning from '{ckpt_path}'" in caplog.text


def test_transfer_learn_variant(
    options_pet, caplog, monkeypatch, tmp_path, MODEL_PATH_PET
):
    monkeypatch.chdir(tmp_path)

    ckpt_path = MODEL_PATH_PET.with_suffix(".ckpt")

    options_pet_transfer_learn = copy.deepcopy(options_pet)
    options_pet_transfer_learn["architecture"]["training"]["finetune"] = {
        "method": "full",
        "read_from": str(ckpt_path),
    }
    options_pet_transfer_learn["training_set"]["systems"]["read_from"] = (
        "ethanol_reduced_100.xyz"
    )
    options_pet_transfer_learn["training_set"]["targets"]["energy/finetuned"] = (
        options_pet_transfer_learn["training_set"]["targets"].pop("energy")
    )
    options_pet_transfer_learn["training_set"]["targets"]["energy/finetuned"]["key"] = (
        "energy"
    )
    options_pet_transfer_learn["training_set"]["targets"]["energy/finetuned"][
        "forces"
    ] = {
        "key": "forces",
    }
    shutil.copy(DATASET_PATH_ETHANOL, "ethanol_reduced_100.xyz")

    caplog.set_level(logging.INFO)
    train_model(options_pet_transfer_learn)

    assert f"Starting finetuning from '{ckpt_path}'" in caplog.text


def test_transfer_learn_inherit_heads(
    options_pet, caplog, monkeypatch, tmp_path, MODEL_PATH_PET
):
    monkeypatch.chdir(tmp_path)

    ckpt_path = MODEL_PATH_PET.with_suffix(".ckpt")

    options_pet_transfer_learn = copy.deepcopy(options_pet)
    options_pet_transfer_learn["architecture"]["training"]["finetune"] = {
        "method": "full",
        "read_from": str(ckpt_path),
        "config": {},
        "inherit_heads": {
            "mtt::energy": "energy",
        },
    }
    options_pet_transfer_learn["training_set"]["targets"]["mtt::energy"] = (
        options_pet_transfer_learn["training_set"]["targets"].pop("energy")
    )
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    caplog.set_level(logging.INFO)
    train_model(options_pet_transfer_learn)
    assert (
        r"Inheriting initial weights for heads and last layers "
        r"for targets: from ['energy'] to ['mtt::energy']" in caplog.text
    )


def test_transfer_learn_inherit_heads_invalid_source(
    options_pet, caplog, monkeypatch, tmp_path, MODEL_PATH_PET
):
    monkeypatch.chdir(tmp_path)

    ckpt_path = MODEL_PATH_PET.with_suffix(".ckpt")

    options_pet_transfer_learn_invalid_source = copy.deepcopy(options_pet)
    options_pet_transfer_learn_invalid_source["architecture"]["training"][
        "finetune"
    ] = {
        "method": "full",
        "read_from": str(ckpt_path),
        "config": {},
        "inherit_heads": {
            "mtt::energy": "foo",
        },
    }
    options_pet_transfer_learn_invalid_source["training_set"]["targets"][
        "mtt::energy"
    ] = options_pet_transfer_learn_invalid_source["training_set"]["targets"].pop(
        "energy"
    )

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    caplog.set_level(logging.INFO)
    match = "source target name 'foo' was not found"
    with pytest.raises(ArchitectureError, match=match):
        train_model(options_pet_transfer_learn_invalid_source)


def test_transfer_learn_inherit_heads_invalid_destination(
    options_pet, caplog, monkeypatch, tmp_path, MODEL_PATH_PET
):
    monkeypatch.chdir(tmp_path)

    ckpt_path = MODEL_PATH_PET.with_suffix(".ckpt")

    options_pet_transfer_learn_invalid_dest = copy.deepcopy(options_pet)
    options_pet_transfer_learn_invalid_dest["architecture"]["training"]["finetune"] = {
        "method": "full",
        "read_from": str(ckpt_path),
        "inherit_heads": {
            "mtt::foo": "energy",
        },
    }
    options_pet_transfer_learn_invalid_dest["training_set"]["targets"][
        "mtt::energy"
    ] = options_pet_transfer_learn_invalid_dest["training_set"]["targets"].pop("energy")

    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    caplog.set_level(logging.INFO)
    match = "destination target name 'mtt::foo' was not found"
    with pytest.raises(ArchitectureError, match=match):
        train_model(options_pet_transfer_learn_invalid_dest)


@pytest.mark.parametrize("target", ["mtt::force", "non_conservative_forces"])
def test_transfer_learn_inherit_heads_deprecated_target_name(
    options_pet, caplog, monkeypatch, tmp_path, target
):
    """`inherit_heads` from a checkpoint trained with `non_conservative_forces`."""
    monkeypatch.chdir(tmp_path)
    ase.io.write("ethanol.xyz", ase.io.read(DATASET_PATH_ETHANOL, ":10"))
    # PET v21 model trained before the rename, with a `non_conservative_forces` target
    checkpoint = (
        Path(__file__).parents[2]
        / "src/metatrain/pet/tests/checkpoints"
        / "model-v21_trainer-v16_non-conservative-forces.ckpt.gz"
    )
    with gzip.open(checkpoint, "rb") as input, open("model.ckpt", "wb") as output:
        shutil.copyfileobj(input, output)

    options_pet["training_set"]["systems"]["read_from"] = "ethanol.xyz"
    options_pet["training_set"]["targets"]["energy"]["key"] = "energy"
    options_pet["training_set"]["targets"][target] = OmegaConf.create(
        {
            "key": "forces",
            "quantity": "force",
            "unit": "eV/A",
            "sample_kind": "atom",
            "type": {"cartesian": {"rank": 1}},
        }
    )
    options_pet["architecture"]["training"]["finetune"] = {
        "method": "full",
        "read_from": "model.ckpt",
        "inherit_heads": {target: "non_conservative_forces"},
    }

    caplog.set_level(logging.INFO)
    match = "'non_conservative_forces' target name is deprecated"
    with pytest.warns(DeprecationWarning, match=match) as record:
        raw_train_model(options_pet)

    message = "instead in the 'inherit_heads' option"
    assert any(message in str(w.message) for w in record)
    new_target = target.replace("non_conservative_forces", "non_conservative_force")
    assert (
        "Inheriting initial weights for heads and last layers for targets: "
        f"from ['non_conservative_force'] to ['{new_target}']" in caplog.text
    )


@pytest.mark.parametrize("move_folder", [True, False])
def test_restart_auto(
    options, caplog, monkeypatch, tmp_path, move_folder, MODEL_PATH_64_BIT
):
    """Test that continuing with the `auto` keyword results in
    a continuation from the most recent checkpoint."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")
    caplog.set_level(logging.INFO)

    ckpt_path = MODEL_PATH_64_BIT.with_suffix(".ckpt")

    # Make up an output directory with some checkpoints
    true_checkpoint_dir = Path("outputs/2021-09-02/00-10-05")
    # as well as some lower-priority checkpoints
    fake_checkpoints_dirs = [
        Path("outputs/2021-08-01/00-00-00"),
        Path("outputs/2021-09-01/00-00-00"),
        Path("outputs/2021-09-02/00-00-00"),
        Path("outputs/2021-09-02/00-10-00"),
        Path("outputs/foo"),
    ]

    for i_ckpt in [1, 2, 3]:
        checkpoint_name = f"model_{i_ckpt}.ckpt"
        # Create the true checkpoint last to ensure it's picked based on timestamp
        for checkpoint_dir in fake_checkpoints_dirs + [true_checkpoint_dir]:
            time.sleep(0.1)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(ckpt_path, checkpoint_dir / checkpoint_name)

    # also check that the timestamp-based implementation works with moved folders
    if move_folder:
        shutil.move("outputs/", "tmp/outputs/")
        shutil.move("tmp/outputs/", "outputs/")

    train_model(options, restart_from=_process_restart_from("auto"))

    assert str(true_checkpoint_dir) in caplog.text
    assert "model_3.ckpt" in caplog.text


def test_restart_auto_no_outputs(options, caplog, monkeypatch, tmp_path):
    """Test that continuing with the `auto` keyword results in
    training from scratch if `outputs/` is not present."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")
    caplog.set_level(logging.INFO)

    train_model(options, restart_from=_process_restart_from("auto"))

    assert "Restart training from" not in caplog.text


def test_restart_different_dataset(options, monkeypatch, tmp_path, MODEL_PATH_64_BIT):
    """Test that continuing training from a checkpoint runs without an error raise
    with a different dataset than the original."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(RESOURCES_PATH / "ethanol_reduced_100.xyz", "ethanol_reduced_100.xyz")

    options["training_set"]["systems"]["read_from"] = "ethanol_reduced_100.xyz"
    options["training_set"]["targets"]["energy"]["key"] = "energy"

    train_model(options, restart_from=MODEL_PATH_64_BIT.with_suffix(".ckpt"))


@pytest.mark.parametrize("seed", [None, 1234])
def test_model_consistency_with_seed(options, monkeypatch, tmp_path, seed):
    """Checks final model consistency with a fixed seed."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # make sure that num_workers=0 for reproducibility on CI
    options = copy.deepcopy(options)
    options["architecture"]["training"]["num_workers"] = 0

    if seed is not None:
        options["seed"] = seed

    os.mkdir("outputs_1/")
    train_model(options, output="model1.pt", checkpoint_dir="outputs_1/")

    if seed is None:
        options["seed"] = RANDOM_SEED + 1

    os.mkdir("outputs_2/")
    train_model(options, output="model2.pt", checkpoint_dir="outputs_2/")

    m1 = torch.load("model1.ckpt", weights_only=False)
    m2 = torch.load("model2.ckpt", weights_only=False)

    m1_state_dict = MetatrainModel.get_state_dict_from_checkpoint(
        m1, "model_state_dict"
    )
    m2_state_dict = MetatrainModel.get_state_dict_from_checkpoint(
        m2, "model_state_dict"
    )

    for tensor_name in m1_state_dict:
        if "type_to_index" in tensor_name or "spliner" in tensor_name:
            continue  # these are always the same for both models

        if "buffer" in tensor_name and (
            "additive" in tensor_name or "scaler" in tensor_name
        ):
            continue  # these are not comparable in general

        if "_mts_helper" in tensor_name:
            # empty tensor
            continue

        tensor1 = m1_state_dict[tensor_name]
        tensor2 = m2_state_dict[tensor_name]

        # only compare tensors
        if isinstance(tensor1, torch.Tensor) and isinstance(tensor2, torch.Tensor):
            if seed is None:
                assert not torch.allclose(tensor1, tensor2)
            else:
                torch.testing.assert_close(tensor1, tensor2)


def test_base_validation(options, monkeypatch, tmp_path):
    """Test that the base options are validated."""
    monkeypatch.chdir(tmp_path)

    options["base_precision"] = 67

    match = r"Input should be 16, 32 or 64"
    with pytest.raises(MetatrainValidationError, match=match):
        train_model(options)


# TODO add parametrize for 16-bit once we have a model that supports this.
@pytest.mark.parametrize("base_precision", [64])
def test_different_base_precision(options, monkeypatch, tmp_path, base_precision):
    """Test different `base_precision`s."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")
    options["base_precision"] = base_precision
    train_model(options)


def test_architecture_error(options, monkeypatch, tmp_path):
    """Test an error raise if there is problem wth the architecture."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["architecture"]["model"] = OmegaConf.create(
        {"soap": {"cutoff": {"radius": -1.0}}}
    )

    with pytest.raises(ArchitectureError, match="originates from an architecture"):
        train_model(options)


def test_oom_error(options, monkeypatch, tmp_path):
    """Test an error raise if there is problem wth the architecture."""

    def oom_error(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError()

    monkeypatch.setattr(metatrain.soap_bpnn.Trainer, "train", oom_error)

    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    match = (
        "The error above likely means that the model ran out of memory during training."
    )
    with pytest.raises(ArchitectureError, match=match):
        train_model(options)


def test_train_split_failure(monkeypatch, tmp_path):
    """Test the potential problem from a split of large to very large datasets.

    See issue #290.
    """
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_ETHANOL, "ethanol_reduced_100.xyz")

    structures = ase.io.read("ethanol_reduced_100.xyz", ":")
    more_structures = structures * 15 + [structures[0]]
    ase.io.write("ethanol_1501.xyz", more_structures)

    # run training with original options
    options = OmegaConf.load(OPTIONS_PATH)
    options["training_set"]["systems"]["read_from"] = "ethanol_1501.xyz"
    options["training_set"]["targets"]["energy"]["key"] = "energy"
    options["validation_set"] = 0.01
    options["test_set"] = 0.85

    train_model(options)


@pytest.mark.parametrize("atomic_types", [[1, 6, 7, 8], [1, 6, 7, 8, 100]])
def test_train_atomic_types(options, monkeypatch, tmp_path, atomic_types):
    """Tests that passing a complete and an over-complete
    list of atomic types works."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")
    options["architecture"]["atomic_types"] = atomic_types
    train_model(options)


def test_train_log_order(caplog, monkeypatch, tmp_path, options):
    """Tests that the log is always printed in the same order for forces
    and virials."""

    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_CARBON, "carbon_reduced_100.xyz")

    options["architecture"]["training"]["num_epochs"] = 5
    options["architecture"]["training"]["log_interval"] = 1

    options["training_set"]["systems"]["read_from"] = str(DATASET_PATH_CARBON)
    options["training_set"]["targets"]["energy"]["read_from"] = str(DATASET_PATH_CARBON)
    options["training_set"]["targets"]["energy"]["key"] = "energy"
    options["training_set"]["targets"]["energy"]["forces"] = {
        "key": "force",
    }
    options["training_set"]["targets"]["energy"]["virial"] = True

    caplog.set_level(logging.INFO)
    train_model(options)
    log_test = caplog.text

    # find all the lines that have "Epoch" in them; these are the lines that
    # contain the training metrics
    epoch_lines = [line for line in log_test.split("\n") if "Epoch" in line]

    # check that "training forces RMSE" comes before "training virial RMSE"
    # in every line
    for line in epoch_lines:
        force_index = line.index("training forces RMSE")
        virial_index = line.index("training virial RMSE")
        assert force_index < virial_index

    # same for validation
    for line in epoch_lines:
        force_index = line.index("validation forces RMSE")
        virial_index = line.index("validation virial RMSE")
        assert force_index < virial_index


def test_train_generic_target(monkeypatch, tmp_path):
    """Test training on a spherical vector target"""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_ETHANOL, "ethanol_reduced_100.xyz")

    # run training with original options
    options = OmegaConf.load(OPTIONS_PATH)
    options["training_set"]["systems"]["read_from"] = "ethanol_reduced_100.xyz"
    options["training_set"]["targets"]["energy"]["type"] = {
        "spherical": {"irreps": [{"o3_lambda": 1, "o3_sigma": 1}]}
    }
    options["training_set"]["targets"]["energy"]["sample_kind"] = "atom"
    options["training_set"]["targets"]["energy"]["key"] = "forces"
    options["architecture"]["training"]["extenders"] = {
        "tensor_basis": {"outputs": "energy"}
    }

    train_model(options)


def test_train_direct_forces(monkeypatch, tmp_path):
    """Test training on a Cartesian vector target"""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_ETHANOL, "ethanol_reduced_100.xyz")

    # run training with original options
    options = OmegaConf.load(OPTIONS_PET_PATH)
    options["training_set"]["systems"]["read_from"] = "ethanol_reduced_100.xyz"
    options["training_set"]["targets"]["energy"]["type"] = {"cartesian": {"rank": 1}}
    options["training_set"]["targets"]["energy"]["sample_kind"] = "atom"
    options["training_set"]["targets"]["energy"]["key"] = "forces"

    train_model(options)


def test_train_density_of_states(monkeypatch, tmp_path):
    """Test training with the ShiftAgnostic MSE loss"""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_DOS, "dos.xyz")

    # run training with original options
    options = OmegaConf.load(OPTIONS_PET_PATH)
    options["training_set"]["systems"]["read_from"] = "dos.xyz"
    options["training_set"]["targets"] = {
        "mtt::dos": {
            "read_from": "dos.xyz",
            "key": "DOS",
            "quantity": "",
            "unit": "",
            "sample_kind": "system",
            "type": "scalar",
            "num_subtargets": 4806,
        }
    }

    options["validation_set"] = copy.deepcopy(options["training_set"])
    options["test_set"] = copy.deepcopy(options["training_set"])
    options["architecture"]["training"]["loss"] = {
        "mtt::dos": {
            "type": "shift_agnostic_mse",
            "weight": 1.0,
            "grad_penalty_weight": 1e-4,
            "int_weight": 2.0,
            "reduction": "mean",
        }
    }
    options["architecture"]["training"]["scale_targets"] = False
    options["architecture"]["training"]["atomic_baseline"] = {"mtt::dos": 0.0}

    train_model(options)


@pytest.mark.parametrize("with_scalar_part", [False, True])
def test_train_generic_target_metatensor(monkeypatch, tmp_path, with_scalar_part):
    """Test training on a spherical rank-2 tensor target in metatensor format"""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM7X, "qm7x_reduced_100.xyz")

    dump_spherical_targets(
        "qm7x_reduced_100.xyz", "qm7x_reduced_100.mts", with_scalar_part
    )

    # run training with original options
    options = OmegaConf.load(OPTIONS_PET_PATH)
    options["training_set"]["systems"]["read_from"] = "qm7x_reduced_100.xyz"
    options["training_set"]["targets"] = {
        "mtt::polarizability": {
            "read_from": "qm7x_reduced_100.mts",
            "type": {
                "spherical": {
                    "irreps": (
                        [{"o3_lambda": 0, "o3_sigma": 1}] if with_scalar_part else []
                    )
                    + [{"o3_lambda": 2, "o3_sigma": 1}]
                }
            },
        }
    }

    train_model(options)


def test_train_disk_dataset(monkeypatch, tmp_path, options):
    """Test that training via the training cli runs without an error raise
    when learning from a `DiskDataset`."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_CARBON, "carbon.xyz")

    disk_dataset_writer = DiskDatasetWriter("carbon.zip")

    all_atoms = read("carbon.xyz", index=":100")
    for count, atoms in enumerate(all_atoms):
        system = systems_to_torch(atoms, dtype=torch.float64)
        system = get_system_with_neighbor_lists(
            system,
            [NeighborListOptions(cutoff=5.0, full_list=True, strict=True)],
        )
        energy_block = TensorBlock(
            values=torch.tensor([[atoms.get_potential_energy()]], dtype=torch.float64),
            samples=Labels(
                names=["system"],
                values=torch.tensor([[count]]),
            ),
            components=[],
            properties=Labels("energy", torch.tensor([[0]])),
        )
        energy_block.add_gradient(
            "positions",
            TensorBlock(
                values=-torch.tensor(
                    atoms.arrays["force"], dtype=torch.float64
                ).unsqueeze(-1),
                samples=Labels(
                    names=["sample", "atom"],
                    values=torch.tensor([[0, i] for i in range(len(atoms))]),
                ),
                components=[Labels("xyz", torch.tensor([[0], [1], [2]]))],
                properties=Labels("energy", torch.tensor([[0]])),
            ),
        )
        energy_block.add_gradient(
            "strain",
            TensorBlock(
                values=-torch.tensor(atoms.info["virial"], dtype=torch.float64)
                .unsqueeze(0)
                .unsqueeze(-1)
                .contiguous(),
                samples=Labels(
                    names=["sample"],
                    values=torch.tensor([[0]]),
                ),
                components=[
                    Labels("xyz_1", torch.tensor([[0], [1], [2]])),
                    Labels("xyz_2", torch.tensor([[0], [1], [2]])),
                ],
                properties=Labels("energy", torch.tensor([[0]])),
            ),
        )
        energy = TensorMap(
            keys=Labels.single(),
            blocks=[energy_block],
        )
        disk_dataset_writer.write([system], {"U0": energy})
    disk_dataset_writer.finish()

    options["training_set"]["systems"]["read_from"] = "carbon.zip"
    train_model(options)


def test_train_disk_dataset_splits_issue_601(monkeypatch, tmp_path, options):
    """Test that training via the training cli runs without an error raise
    when learning from multiple `DiskDataset` objects for training and test datasets, as
    per issue https://github.com/metatensor/metatrain/issues/601."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    for subset_name, xyz_idxs in zip(
        ["training", "test"], [range(0, 80), range(80, 100)], strict=True
    ):
        disk_dataset_writer = DiskDatasetWriter(f"qm9_reduced_100_{subset_name}.zip")
        for subset_i, xyz_i in enumerate(xyz_idxs):
            frame = read("qm9_reduced_100.xyz", index=xyz_i)
            system = systems_to_torch(frame, dtype=torch.float64)
            system = get_system_with_neighbor_lists(
                system,
                [NeighborListOptions(cutoff=5.0, full_list=True, strict=True)],
            )
            energy = TensorMap(
                keys=Labels.single(),
                blocks=[
                    TensorBlock(
                        values=torch.tensor([[frame.info["U0"]]], dtype=torch.float64),
                        samples=Labels(
                            names=["system"],
                            values=torch.tensor([[subset_i]]),
                        ),
                        components=[],
                        properties=Labels("energy", torch.tensor([[0]])),
                    )
                ],
            )
            disk_dataset_writer.write([system], {"energy": energy})
        disk_dataset_writer.finish()

        options[f"{subset_name}_set"] = {
            "systems": {
                "read_from": f"qm9_reduced_100_{subset_name}.zip",
                "length_unit": "angstrom",
            },
            "targets": {
                "energy": {
                    "read_from": f"qm9_reduced_100_{subset_name}.zip",
                    "unit": "eV",
                }
            },
        }
    train_model(options)


def test_train_memmap_dataset(monkeypatch, tmp_path, options_pet):
    """Test that training via the training cli runs without an error raise
    when learning from a `MemmapDataset`."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_CARBON, "carbon.xyz")
    structures = read("carbon.xyz", index=":")
    _write_dataset_to_memmap(structures, "carbon/")

    options_pet["training_set"]["systems"]["read_from"] = "carbon/"
    options_pet["training_set"]["targets"]["energy"]["key"] = "e"
    options_pet["training_set"]["targets"]["energy"]["forces"] = OmegaConf.create(
        {"key": "f"}
    )
    options_pet["training_set"]["targets"]["energy"]["stress"] = OmegaConf.create(
        {"key": "s"}
    )
    options_pet["training_set"]["targets"]["non_conservative_force"] = OmegaConf.create(
        {
            "key": "f",
            "quantity": "force",
            "unit": "eV/A",
            "sample_kind": "atom",
            "type": {"cartesian": {"rank": 1}},
        }
    )
    options_pet["training_set"]["targets"]["non_conservative_stress"] = (
        OmegaConf.create(
            {
                "key": "s",
                "quantity": "pressure",
                "unit": "eV/A^3",
                "type": {"cartesian": {"rank": 2}},
            }
        )
    )

    train_model(options_pet)


def _train_on_legacy_force_target(options):
    """Train on 10 ethanol frames, with forces under the deprecated target name."""
    ase.io.write("ethanol.xyz", ase.io.read(DATASET_PATH_ETHANOL, ":10"))
    options["training_set"]["systems"]["read_from"] = "ethanol.xyz"
    options["training_set"]["targets"]["energy"]["key"] = "energy"
    options["training_set"]["targets"]["non_conservative_forces"] = OmegaConf.create(
        {
            "key": "forces",
            "quantity": "force",
            "unit": "eV/A",
            "sample_kind": "atom",
            "type": {"cartesian": {"rank": 1}},
        }
    )
    options["architecture"]["training"]["batch_size"] = 2


@pytest.mark.parametrize(
    "name, value",
    [
        ("loss", {"non_conservative_forces": {"weight": 0.1}}),
        ("fixed_scaling_weights", {"non_conservative_forces": 1.0}),
        ("atomic_baseline", {"non_conservative_forces": 0.0}),
        ("per_structure_targets", ["non_conservative_forces"]),
    ],
)
def test_train_deprecated_target_name_in_training_option(
    monkeypatch, tmp_path, options_pet, name, value
):
    """Training options keyed by target name get the target rename too."""
    monkeypatch.chdir(tmp_path)
    _train_on_legacy_force_target(options_pet)
    options_pet["architecture"]["training"][name] = value

    # without `setup_logging`, which sends the warnings to the logger
    match = "'non_conservative_forces' target name is deprecated"
    with pytest.warns(DeprecationWarning, match=match) as record:
        raw_train_model(options_pet)

    option = OmegaConf.load("options_restart.yaml")["architecture"]["training"][name]
    assert "non_conservative_force" in option
    assert "non_conservative_forces" not in option
    assert any(f"instead in the '{name}' option" in str(w.message) for w in record)


@pytest.mark.parametrize(
    "name, value", [("readout_type", "one-hot"), ("head_type", "per_block")]
)
def test_train_deprecated_target_name_in_model_option(
    monkeypatch, tmp_path, options_pet, name, value
):
    """Model hypers keyed by target name get the target rename too."""
    monkeypatch.chdir(tmp_path)
    _train_on_legacy_force_target(options_pet)
    options_pet["architecture"]["model"] = {name: {"non_conservative_forces": value}}

    match = "'non_conservative_forces' target name is deprecated"
    with pytest.warns(DeprecationWarning, match=match) as record:
        raw_train_model(options_pet)
    assert any(f"instead in the '{name}' option" in str(w.message) for w in record)

    checkpoint = torch.load("model.ckpt", weights_only=False)
    hypers = checkpoint["core"]["model_data"]["model_hypers"]
    assert hypers[name] == {"non_conservative_force": value}


@pytest.mark.parametrize(
    "hypers",
    [
        {"outputs": "non_conservative_forces"},
        # validating the short form gives this warning with any target name
        pytest.param(
            "non_conservative_forces",
            marks=pytest.mark.filterwarnings(
                "ignore:Pydantic serializer warnings:UserWarning"
            ),
        ),
    ],
)
def test_train_deprecated_target_name_in_extender(
    monkeypatch, tmp_path, options, hypers
):
    """Extender outputs get the target rename too, in the full and the short form."""
    monkeypatch.chdir(tmp_path)
    _train_on_legacy_force_target(options)
    # SOAP-BPNN predicts the force through the tensor basis extender
    options["architecture"]["training"]["extenders"] = {"tensor_basis": hypers}

    match = "'non_conservative_forces' target name is deprecated"
    with pytest.warns(DeprecationWarning, match=match) as record:
        raw_train_model(options)
    message = "instead in the 'tensor_basis' extender"
    assert any(message in str(w.message) for w in record)

    training = OmegaConf.load("options_restart.yaml")["architecture"]["training"]
    assert training["extenders"]["tensor_basis"]["outputs"] == "non_conservative_force"


@pytest.mark.skipif(not WANDB_AVAILABLE.present, reason=WANDB_AVAILABLE.message)
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="wandb 'latest-run' symlink not created on Windows without high privileges",
)
def test_train_wandb_logger(monkeypatch, tmp_path):
    """Test that training via the training cli runs with an attached wandb logger."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # Add wandb logger to the options
    options = OmegaConf.load(OPTIONS_PATH)
    options["wandb"] = {"mode": "offline"}
    OmegaConf.save(config=options, f="options.yaml")

    command = ["mtt", "train", "options.yaml"]
    subprocess.check_call(command)

    # test that logfile contains options
    with open("wandb/latest-run/logs/debug.log") as f:
        file_log = f.read()

    assert "'base_precision': 32" in file_log
    assert "'seed': 42" in file_log


def test_train_mixed_stress(monkeypatch, tmp_path, options_pet):
    """Test that training works with structures with and without stress in the same
    dataset (e.g., bulk with stress, molecule/slab with NaN stress)."""

    monkeypatch.chdir(tmp_path)

    # Create structures with mixed stress: bulk, molecule, and slab
    calculator = EMT()
    structures = []

    # Create multiple bulk structures with valid stress
    for _ in range(10):
        bulk = ase.build.bulk("Cu", "fcc", a=3.6, cubic=True)
        bulk.rattle(0.01)  # Small perturbation to make structures different
        bulk.calc = calculator
        bulk.info["energy"] = bulk.get_potential_energy()
        bulk.arrays["forces"] = bulk.get_forces()
        bulk.info["stress"] = bulk.get_stress(voigt=False)
        bulk.calc = None
        structures.append(bulk)

    # Create multiple molecules with NaN stress (stress not defined for molecules)
    for i in range(10):
        molecule = ase.Atoms("Cu2", positions=[[0, 0, 0], [2.5 + 0.1 * i, 2.5, 2.5]])
        molecule.calc = calculator
        molecule.info["energy"] = molecule.get_potential_energy()
        molecule.arrays["forces"] = molecule.get_forces()
        molecule.info["stress"] = np.full((3, 3), np.nan, dtype=np.float64)
        molecule.calc = None
        structures.append(molecule)

    # Create multiple slabs with NaN stress (stress not defined for slabs)
    for _ in range(10):
        slab = ase.build.fcc111("Cu", size=(2, 2, 4), vacuum=10.0)
        slab.pbc = (True, True, False)
        slab.rattle(0.01)  # Small perturbation
        slab.calc = calculator
        slab.info["energy"] = slab.get_potential_energy()
        slab.arrays["forces"] = slab.get_forces()
        slab.info["stress"] = np.full((3, 3), np.nan, dtype=np.float64)
        slab.calc = None
        structures.append(slab)

    # Write structures to file
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Skipping unhashable information",
            category=UserWarning,
        )
        ase.io.write("structures.xyz", structures)

    # Configure options to use the mixed stress dataset
    options_pet["training_set"]["systems"]["read_from"] = "structures.xyz"
    options_pet["training_set"]["targets"]["energy"]["key"] = "energy"
    options_pet["training_set"]["targets"]["energy"]["forces"] = OmegaConf.create(
        {"key": "forces"}
    )
    options_pet["training_set"]["targets"]["energy"]["stress"] = OmegaConf.create(
        {"key": "stress"}
    )
    options_pet["training_set"]["targets"]["non_conservative_stress"] = (
        OmegaConf.create(
            {
                "key": "stress",
                "quantity": "pressure",
                "unit": "eV/A^3",
                "type": {"cartesian": {"rank": 2}},
            }
        )
    )
    options_pet["architecture"]["training"]["num_epochs"] = 1
    options_pet["architecture"]["training"]["batch_size"] = 10
    options_pet["test_set"] = 0.0  # No test set
    options_pet["validation_set"] = 0.5  # 50% validation

    # Train the model - this should not raise an error
    # We expect warnings about cell vectors with non-periodic boundaries
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "A conversion to `System` was requested for an `ase.Atoms` object "
                "with one or more non-zero cell vectors"
            ),
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="Requested dataset",
            category=UserWarning,
        )
        train_model(options_pet)


def _write_dataset_to_memmap(structures, filename):
    """Helper function to write a list of `ase.Atoms` objects to a `MemmapDataset`."""

    root = Path("carbon/")
    root.mkdir()

    ns_path = root / "ns.npy"
    na_path = root / "na.npy"
    a_path = root / "a.bin"
    x_path = root / "x.bin"
    c_path = root / "c.bin"
    e_path = root / "e.bin"
    f_path = root / "f.bin"
    s_path = root / "s.bin"

    ns = len(structures)
    na = np.cumsum(np.array([0] + [len(s) for s in structures], dtype=np.int64))
    np.save(ns_path, ns)
    np.save(na_path, na)

    a_mm = np.memmap(a_path, dtype="int32", mode="w+", shape=(na[-1],))
    x_mm = np.memmap(x_path, dtype="float32", mode="w+", shape=(na[-1], 3))
    c_mm = np.memmap(c_path, dtype="float32", mode="w+", shape=(ns, 3, 3))
    e_mm = np.memmap(e_path, dtype="float32", mode="w+", shape=(ns, 1))
    f_mm = np.memmap(f_path, dtype="float32", mode="w+", shape=(na[-1], 3))
    s_mm = np.memmap(s_path, dtype="float32", mode="w+", shape=(ns, 3, 3))

    for i, s in enumerate(structures):
        a_mm[na[i] : na[i + 1]] = s.numbers
        x_mm[na[i] : na[i + 1]] = s.get_positions()
        c_mm[i] = s.get_cell()[:]
        e_mm[i] = s.get_potential_energy()
        f_mm[na[i] : na[i + 1]] = s.arrays["force"]
        s_mm[i] = -s.info["virial"] / s.get_volume()

    a_mm.flush()
    x_mm.flush()
    c_mm.flush()
    e_mm.flush()
    f_mm.flush()
    s_mm.flush()


@pytest.mark.parametrize(
    "batch_size,validation_samples",
    [
        (5, 2),  # 2 validation samples with batch size 5
        (10, 3),  # 3 validation samples with batch size 10
    ],
)
def test_small_validation_set_with_large_batch_size(
    monkeypatch, tmp_path, batch_size, validation_samples
):
    """Test that training works with validation sets smaller than batch size.

    This test verifies that the fix for issue #711 works correctly -
    validation datasets with fewer samples than the batch size should not
    raise a ValueError and training should complete successfully.

    Before the fix, this would fail with:
    ValueError: A validation dataset has fewer samples (X) than the batch size (Y).
    Please reduce the batch size.
    """
    monkeypatch.chdir(tmp_path)

    # Read the original dataset
    systems = read(DATASET_PATH_QM9, ":")

    # Create training set with enough samples for training
    training_samples = max(
        15, batch_size + validation_samples + 5
    )  # Ensure we have enough samples

    # Write training dataset
    ase.io.write("training.xyz", systems[:training_samples])

    # Write validation dataset with exact number of samples we want to test
    ase.io.write(
        "validation.xyz",
        systems[training_samples : training_samples + validation_samples],
    )

    # Create options with explicit file-based datasets and PET architecture
    options = OmegaConf.create(
        {
            "seed": 42,
            "architecture": {
                "name": "pet",
                "training": {
                    "batch_size": batch_size,
                    "num_epochs": 1,  # Just one epoch to verify it works
                },
            },
            "training_set": {
                "systems": {
                    "read_from": "training.xyz",
                    "length_unit": "angstrom",
                },
                "targets": {
                    "energy": {
                        "key": "U0",
                        "unit": "eV",
                    }
                },
            },
            "validation_set": {
                "systems": {
                    "read_from": "validation.xyz",
                    "length_unit": "angstrom",
                },
                "targets": {
                    "energy": {
                        "key": "U0",
                        "unit": "eV",
                    }
                },
            },
            "test_set": 0.0,  # No test set needed for this test
        }
    )

    OmegaConf.save(config=options, f="options.yaml")

    # Training should complete successfully without ValueError
    # The test_set=0.0 may generate a UserWarning, which is expected
    with pytest.warns(UserWarning, match="Requested dataset of zero length"):
        train_model(options)


def test_build_dataloaders_min_size_constraints():
    """Regression test for issue #711.

    The training-dataset size constraint is enforced unconditionally by
    ``build_train_dataloaders``. The corresponding validation-dataset never had
    a real technical reason to enforce it: an undersized ``DataLoader`` just
    yields one smaller batch, so ``build_val_dataloaders`` never raises.
    """
    small_dataset = list(range(3))
    batch_size = 8

    with pytest.raises(ValueError, match="training dataset has fewer samples"):
        build_train_dataloaders(
            train_datasets=[small_dataset],
            train_distributed_samplers=[None],
            collate_fn_train=None,
            batch_size=batch_size,
            max_atoms_per_batch=None,
            min_atoms_per_batch=0,
            num_workers=0,
        )

    # The same undersized dataset does not raise on the validation side...
    dataloaders = build_val_dataloaders(
        val_datasets=[small_dataset],
        val_distributed_samplers=[None],
        collate_fn_val=lambda batch: batch,
        batch_size=batch_size,
        max_atoms_per_batch=None,
        num_workers=0,
    )
    assert len(dataloaders) == 1

    # ...and iterating it actually yields the (smaller) batch, rather than
    # silently dropping it.
    batches = list(dataloaders[0])
    assert len(batches) == 1
    assert len(batches[0]) == len(small_dataset)


def test_soap_bpnn_trains_with_undersized_validation_set(
    options, monkeypatch, tmp_path
):
    """End-to-end regression test for issue #711 on the SOAP-BPNN trainer:
    training must complete even when the validation set is smaller than the
    batch size. PET's equivalent is covered by
    ``test_small_validation_set_with_large_batch_size``.
    """
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["architecture"]["training"]["num_epochs"] = 1
    options["validation_set"] = 0.01  # ~1 sample, far below batch_size

    train_model(options)


# ============================================================================
# Tests for explicit indices feature
# ============================================================================


def test_train_with_training_set_indices(monkeypatch, tmp_path, options):
    """Training with explicit indices in training_set config."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # Use only first 80 samples via indices, fraction splits for val/test
    train_idx = list(range(80))
    options["training_set"]["indices"] = train_idx
    options["validation_set"] = 0.1
    options["test_set"] = 0.1

    train_model(options)
    assert Path("model.pt").is_file()


def test_train_with_indices_only_validation(monkeypatch, tmp_path, options):
    """Training with indices-only validation_set (no systems/targets)."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    options["training_set"]["indices"] = list(range(80))
    options["validation_set"] = OmegaConf.create({"indices": list(range(80, 100))})
    options["test_set"] = 0.1  # 10% of training for test

    train_model(options)
    assert Path("model.pt").is_file()


def test_train_with_indices_file(monkeypatch, tmp_path, options):
    """Training with indices loaded from file."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # Write indices to file
    Path("train_idx.txt").write_text("\n".join(str(i) for i in range(80)))
    Path("val_idx.txt").write_text("\n".join(str(i) for i in range(80, 100)))

    options["training_set"]["indices"] = "train_idx.txt"
    options["validation_set"] = OmegaConf.create({"indices": "val_idx.txt"})
    options["test_set"] = 0.1

    train_model(options)
    assert Path("model.pt").is_file()


def test_train_multi_dataset_with_indices(monkeypatch, tmp_path, options):
    """Multi-dataset training with full config including indices."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # Two training sets from same file with different indices
    # Must use full config (systems/targets/indices) for each
    base_config = OmegaConf.to_container(options["training_set"])
    options["training_set"] = OmegaConf.create(
        [
            {**base_config, "indices": list(range(0, 35))},
            {**base_config, "indices": list(range(35, 70))},
        ]
    )
    # Validation also needs full config for multi-dataset
    options["validation_set"] = OmegaConf.create(
        [
            {**base_config, "indices": list(range(70, 85))},
            {**base_config, "indices": list(range(85, 100))},
        ]
    )
    options["test_set"] = 0.1

    train_model(options)
    assert Path("model.pt").is_file()


def test_indices_only_multi_dataset_error(monkeypatch, tmp_path, options):
    """indices-only config raises error for multi-dataset."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    base_config = OmegaConf.to_container(options["training_set"])
    options["training_set"] = OmegaConf.create(
        [
            {**base_config, "indices": list(range(0, 50))},
            {**base_config, "indices": list(range(50, 100))},
        ]
    )
    # indices-only doesn't work with multi-dataset
    options["validation_set"] = OmegaConf.create({"indices": list(range(80, 100))})

    with pytest.raises(ValueError, match="indices-only.*multi"):
        train_model(options)


def test_indices_out_of_range_error(monkeypatch, tmp_path, options):
    """Index exceeding dataset size raises clear error."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_QM9, "qm9_reduced_100.xyz")

    # Index 999 exceeds dataset size of 100
    options["training_set"]["indices"] = [0, 1, 999]
    options["validation_set"] = 0.1

    with pytest.raises(ValueError, match="out of range"):
        train_model(options)


def test_input_sanitized(monkeypatch, tmp_path, options_spherical):
    """Checks that the input is sanitized before training
    by passing a deprecated option that should be removed
    during sanitization."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATASET_PATH_SPHERICAL, "spherical_disk_dataset.zip")
    options_spherical = copy.deepcopy(options_spherical)

    options_spherical["training_set"]["indices"] = [0]
    options_spherical["validation_set"] = {"indices": [0]}
    options_spherical["test_set"] = {"indices": [0]}

    target_name = "mtt::electron_density_basis"
    target_options = options_spherical["training_set"]["targets"][target_name]
    del target_options["sample_kind"]
    target_options["per_atom"] = True

    with pytest.warns(
        DeprecationWarning,
        match="The `per_atom` key in target specifications is deprecated",
    ):
        train_model(options_spherical)
