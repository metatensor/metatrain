"""Tests of the field_mse loss, against references computed with PySCF (see
``tests/resources/atomic_basis/generate.py``)."""

import json
import re
from collections import Counter

import pytest
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import System

from metatrain.utils.atomic_basis.basis import integrals
from metatrain.utils.atomic_basis.metric import MetricBuilder
from metatrain.utils.augmentation import O3Augmenter
from metatrain.utils.data.target_info import get_generic_target_info
from metatrain.utils.loss import FieldMSELoss, create_loss

from ..conftest import RESOURCES_PATH
from ..resources.atomic_basis.basis import BASIS, write_basis


REFERENCES = json.loads(
    (RESOURCES_PATH / "atomic_basis" / "reference.json").read_text()
)
TARGET = "mtt::density"


@pytest.fixture(scope="module")
def aux_basis(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("atomic_basis") / "basis.json")
    write_basis(path)
    return path


@pytest.fixture
def systems():
    return [
        System(
            types=torch.tensor(reference["types"]),
            positions=torch.tensor(reference["positions"], dtype=torch.float64),
            cell=torch.zeros(3, 3, dtype=torch.float64),
            pbc=torch.tensor([False, False, False]),
        )
        for reference in REFERENCES
    ]


def _target(systems, seed):
    """Random coefficients, densified and padded with NaN as by the trainer."""
    generator = torch.Generator().manual_seed(seed)
    types = [z for system in systems for z in system.types.tolist()]
    samples = torch.tensor(
        [[i, atom] for i, system in enumerate(systems) for atom in range(len(system))]
    )
    counts = {z: Counter(angular for angular, _ in BASIS[z]) for z in set(types)}
    blocks, keys = [], []
    for angular in sorted({a for c in counts.values() for a in c}):
        n_max = max(c.get(angular, 0) for c in counts.values())
        values = torch.full(
            (len(types), 2 * angular + 1, n_max), torch.nan, dtype=torch.float64
        )
        for atom, z in enumerate(types):
            n = counts[z].get(angular, 0)
            values[atom, :, :n] = torch.randn(
                2 * angular + 1, n, generator=generator, dtype=torch.float64
            )
        keys.append([angular, 1])
        blocks.append(
            TensorBlock(
                values=values,
                samples=Labels(["system", "atom"], samples),
                components=[
                    Labels(["o3_mu"], torch.arange(-angular, angular + 1)[:, None])
                ],
                properties=Labels(["n"], torch.arange(n_max)[:, None]),
            )
        )
    return TensorMap(Labels(["o3_lambda", "o3_sigma"], torch.tensor(keys)), blocks)


def _map(tensor, function):
    return TensorMap(
        tensor.keys,
        [
            TensorBlock(
                function(block.values, int(key["o3_lambda"])),
                block.samples,
                block.components,
                block.properties,
            )
            for key, block in tensor.items()
        ],
    )


def _dense(tensor):
    """The padding filled with a large number, as in the output of a model."""
    return _map(tensor, lambda values, _: torch.nan_to_num(values, nan=1e3))


def _vectors(tensor, systems):
    """Coefficients of each system in the order of PySCF, with explicit loops."""
    vectors, row = [], 0
    for system in systems:
        vector = []
        for _ in range(len(system)):
            for key in sorted(tensor.keys, key=lambda key: int(key[0])):
                values = tensor.block(key).values[row]
                order = [2, 0, 1] if int(key[0]) == 1 else range(values.shape[0])
                for n in range(values.shape[1]):
                    for m in order:
                        if not torch.isnan(values[m, n]):
                            vector.append(values[m, n])
            row += 1
        vectors.append(torch.stack(vector))
    return vectors


class _NoScaler:
    def apply_scales(self, systems, targets, **kwargs):
        return targets


class _Scaler:
    """Scales the targets by ``1 + atomic type + angular momentum``."""

    def apply_scales(self, systems, targets, remove=False, **kwargs):
        types = torch.cat([system.types for system in systems])

        def scale(values, angular):
            scales = 1 + types[:, None, None] + angular
            return values / scales if remove else values * scales

        return {name: _map(tensor, scale) for name, tensor in targets.items()}


def _loss(aux_basis, scaler=None, length_unit="angstrom", **kwargs):
    return FieldMSELoss(
        TARGET,
        None,
        1.0,
        "none",
        aux_basis=aux_basis,
        scaler=scaler or _NoScaler(),
        length_unit=length_unit,
        **kwargs,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("metric", ["overlap", "coulomb"])
def test_matrices_match_pyscf(metric, device, aux_basis, systems):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    builder = MetricBuilder(aux_basis, metric)
    geometries = [(system.types, system.positions) for system in systems]
    for dtype, rtol in ((torch.float64, 1e-9), (torch.float32, 1e-5)):
        matrices = builder.compute_batch(geometries, torch.device(device), dtype)
        for matrix, reference in zip(matrices, REFERENCES, strict=True):
            vector = torch.sin(torch.arange(1, len(matrix) + 1, dtype=torch.float64))
            expected = torch.tensor(reference[metric], dtype=torch.float64)
            error = (matrix.cpu().double() @ vector - expected).norm() / expected.norm()
            assert error < rtol


def test_float32_matrices_at_high_angular_momenta(aux_basis):
    """Check float32 Coulomb matrices of two nearly coincident Gd atoms, whose l = 6
    shells need Boys functions up to order 12."""
    types = torch.tensor([64, 64])
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=torch.float64)
    builder = MetricBuilder(aux_basis, "coulomb")
    cpu = torch.device("cpu")
    (expected,) = builder.compute_batch([(types, positions)], cpu, torch.float64)
    (matrix,) = builder.compute_batch([(types, positions)], cpu, torch.float32)
    torch.testing.assert_close(matrix.double(), expected, rtol=1e-4, atol=1e-4)


def test_integrals_match_pyscf(aux_basis, systems):
    for system, reference in zip(systems, REFERENCES, strict=True):
        torch.testing.assert_close(
            integrals(aux_basis, system.types),
            torch.tensor(reference["integrals"], dtype=torch.float64),
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_loss_matches_the_quadratic_form(device, aux_basis, systems):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    target = _target(systems, 0)
    prediction = _dense(_target(systems, 1))
    loss = _loss(aux_basis, metric="coulomb").compute(
        {TARGET: prediction.to(device=device)},
        {TARGET: target.to(device=device)},
        systems=[system.to(device=device) for system in systems],
    )
    loss = loss.cpu()

    # NaN where the target is padded
    padded = _map(
        prediction,
        lambda values, angular: (
            values + 0 * target.block({"o3_lambda": angular}).values
        ),
    )
    deltas = [
        p - t
        for p, t in zip(
            _vectors(padded, systems), _vectors(target, systems), strict=True
        )
    ]
    geometries = [(system.types, system.positions) for system in systems]
    matrices = MetricBuilder(aux_basis, "coulomb").compute_batch(
        geometries, torch.device("cpu")
    )
    for i, (delta, matrix) in enumerate(zip(deltas, matrices, strict=True)):
        torch.testing.assert_close(loss[i], delta @ matrix @ delta, rtol=1e-9, atol=0)


def test_loss_undoes_the_removed_scale(aux_basis, systems):
    target = _target(systems, 0)
    prediction = _dense(_target(systems, 1))
    expected = _loss(aux_basis).compute(
        {TARGET: prediction}, {TARGET: target}, systems=systems
    )

    scaler = _Scaler()
    scaled_target = scaler.apply_scales(systems, {TARGET: target}, remove=True)
    scaled_prediction = scaler.apply_scales(systems, {TARGET: prediction}, remove=True)
    loss = _loss(aux_basis, scaler).compute(
        scaled_prediction, scaled_target, systems=systems
    )
    torch.testing.assert_close(loss, expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("determinant", [1.0, -1.0])
def test_loss_is_invariant_under_o3(determinant, aux_basis, systems):
    target = _target(systems, 0)
    zeros = _dense(_map(target, lambda values, _: 0 * values))
    irreps = [
        {"o3_lambda": int(key[0]), "o3_sigma": 1, "num": len(block.properties)}
        for key, block in target.items()
    ]
    info = get_generic_target_info(
        TARGET,
        {
            "quantity": "",
            "unit": "",
            "type": {"spherical": {"irreps": irreps}},
            "num_subtargets": 1,
            "sample_kind": "atom",
        },
    )
    rotations = []
    for seed in range(len(systems)):
        generator = torch.Generator().manual_seed(seed)
        q, _ = torch.linalg.qr(
            torch.randn(3, 3, generator=generator, dtype=torch.float64)
        )
        rotations.append(q * determinant / torch.linalg.det(q))
    rotated_systems, rotated, _ = O3Augmenter({TARGET: info}).apply_augmentations(
        systems, {TARGET: target}, rotations
    )

    loss = _loss(aux_basis, metric="coulomb")
    original = loss.compute({TARGET: zeros}, {TARGET: target}, systems=systems)
    augmented = loss.compute(
        {TARGET: zeros},
        {TARGET: rotated[TARGET]},
        systems=rotated_systems,
    )
    torch.testing.assert_close(augmented, original, rtol=1e-9, atol=0)

    # rotating only the geometry changes the loss
    geometry_only = loss.compute(
        {TARGET: zeros}, {TARGET: target}, systems=rotated_systems
    )
    assert not torch.allclose(geometry_only, original, rtol=1e-4)


SPIN_WARNING = re.escape(
    "the spin options of the 'field_mse' loss need the reference as stored in the "
    f"dataset: make sure the atomic baseline of '{TARGET}' is disabled, with "
    f"`atomic_baseline: {{{TARGET}: 0.0}}` in the training options."
)


def test_mask_zero_targets(aux_basis, systems):
    n_first = len(systems[0])
    target = _map(
        _target(systems, 0),
        lambda values, _: torch.cat([values[:n_first], 0 * values[n_first:]]),
    )
    prediction = _dense(_target(systems, 1))
    args = ({TARGET: prediction}, {TARGET: target}, None, systems)
    plain = _loss(aux_basis).compute(*args)
    with pytest.warns(UserWarning, match=SPIN_WARNING):
        masked = _loss(aux_basis, mask_zero_targets=True).compute(*args)
    torch.testing.assert_close(masked, plain[:1])


def test_sign_invariant_singlets(aux_basis, systems):
    n_first = len(systems[0])

    def l0(values, angular):
        if angular != 0:
            return values
        # the first system integrates to zero, the second far from it
        return torch.cat([0 * values[:n_first], values[n_first:].abs() + 1])

    target = _map(_target(systems, 0), l0)
    prediction = _dense(_map(target, lambda values, _: -values))
    args = ({TARGET: prediction}, {TARGET: target}, None, systems)
    plain = _loss(aux_basis).compute(*args)
    with pytest.warns(UserWarning, match=SPIN_WARNING):
        invariant = _loss(aux_basis, sign_invariant_singlets=True).compute(*args)
    assert plain[0] > 1 and abs(invariant[0]) < 1e-12 * plain[0]
    assert invariant[1] == plain[1]


def test_no_gradient_through_the_padding(aux_basis, systems):
    target = _target(systems, 0)
    prediction = _dense(_target(systems, 1))
    values = [block.values.requires_grad_() for block in prediction.blocks()]
    loss = _loss(aux_basis).compute(
        {TARGET: prediction}, {TARGET: target}, systems=systems
    )
    loss.sum().backward()
    for value, block in zip(values, target.blocks(), strict=True):
        assert (value.grad[torch.isnan(block.values)] == 0).all()


def test_length_unit(aux_basis, systems):
    """Check that positions in nm give the same loss as in Angstrom."""
    target = _target(systems, 0)
    prediction = _dense(_target(systems, 1))
    in_nm = [
        System(
            types=system.types,
            positions=system.positions / 10,
            cell=system.cell,
            pbc=system.pbc,
        )
        for system in systems
    ]
    angstrom = _loss(aux_basis).compute(
        {TARGET: prediction}, {TARGET: target}, None, systems
    )
    nm = _loss(aux_basis, length_unit="nm").compute(
        {TARGET: prediction}, {TARGET: target}, None, in_nm
    )
    torch.testing.assert_close(nm, angstrom)


def test_errors(aux_basis, systems):
    target = _target(systems, 0)
    prediction = _dense(target)
    loss = _loss(aux_basis)

    message = (
        "the 'field_mse' loss on target 'mtt::density' requires the systems of the "
        "batch."
    )
    with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
        loss.compute({TARGET: prediction}, {TARGET: target})

    message = (
        f"target 'mtt::density' has 101 coefficients in this batch, and the "
        f"'{aux_basis}' auxiliary basis 23. Check that 'aux_basis' is the basis the "
        "dataset was fitted in."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        loss.compute({TARGET: prediction}, {TARGET: target}, systems=systems[:1])

    periodic = System(
        types=systems[0].types,
        positions=systems[0].positions,
        cell=10.0 * torch.eye(3, dtype=torch.float64),
        pbc=torch.tensor([True, True, True]),
    )
    message = "the 'field_mse' loss only supports non-periodic systems."
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        loss.compute({TARGET: prediction}, {TARGET: target}, systems=[periodic])

    kwargs = dict(
        name=TARGET, gradient=None, weight=1.0, reduction="mean", aux_basis=aux_basis
    )
    message = (
        "the 'field_mse' loss needs the scaler of the model, which the trainer of "
        "this architecture does not provide."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        create_loss("field_mse", **kwargs)
