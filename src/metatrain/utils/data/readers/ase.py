import logging
import re
import warnings
from contextlib import contextmanager
from io import TextIOWrapper
from itertools import islice
from pathlib import Path, PurePath
from tempfile import TemporaryFile
from typing import IO, Any, Iterator, List, Tuple, Union

import ase.io
import ase.io.extxyz
import torch
from ase.io.formats import get_compression, open_with_compression
from ase.stress import voigt_6_to_full_3x3_stress
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import System, systems_to_torch
from omegaconf import DictConfig

from ..target_info import TargetInfo, get_energy_target_info, get_generic_target_info


_PROPERTIES = re.compile(
    r"""(?<!\S)Properties\s*=\s*(?:"(?P<double>[^"]+)"|'(?P<single>[^']+)'"""
    r"""|\{(?P<braces>[^}]+)\}|\[(?P<brackets>[^\]]+)\]|(?P<bare>[^\s"'{}\[\]]+))"""
    r"""|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\{[^}]*\}|\[[^\]]*\]"""
)
_PROPERTY_SEPARATOR = re.compile(r"(?<!:):(?!:)")
_TEMP_PREFIX = "__mtt_extxyz_"


def _xyz_lines(source: IO[str]) -> Iterator[Tuple[str, bool]]:
    """Yield XYZ lines, marking only the second line of each frame as its header.

    :param source: Open XYZ text stream.
    :yield: The original line and a flag indicating whether it is a frame header.
    :ytype: Tuple[str, bool]
    """
    for line in source:
        yield line, False
        if line.strip().isdigit():
            header = next(source, None)
            if header is None:
                return
            yield header, True
            for atom_line in islice(source, int(line)):
                yield atom_line, False


def _split_xyz_properties(
    header: str,
) -> Tuple[Union[Tuple[int, int], None], List[str]]:
    # Ignore lookalike text inside quoted metadata and preserve the schema span.
    for match in _PROPERTIES.finditer(header):
        if match.lastgroup is not None:
            fields = _PROPERTY_SEPARATOR.split(match.group(match.lastgroup))
            if len(fields) % 3 == 0:
                return match.span(match.lastgroup), fields
            break
    return None, []


def _open_xyz_text(path: Path) -> TextIOWrapper:
    return TextIOWrapper(
        open_with_compression(str(path), "rb"), encoding="utf-8", newline=""
    )


def _first_frame_has_namespaced_properties(path: Path) -> bool:
    with _open_xyz_text(path) as source:
        count = next((line.strip() for line in source if line.strip()), "")
        if not count.isdigit():
            return False
        header = next(source, "")
    if "Properties" not in header or "::" not in header:
        return False
    _, fields = _split_xyz_properties(header)
    return any("::" in name for name in fields[::3])


@contextmanager
def _encoded_xyz(path: Path) -> Iterator[Tuple[Union[IO[str], None], dict[str, str]]]:
    """Open a temporary ASE-compatible copy only when a column needs encoding.

    :param path: Path to the original XYZ file, which may be compressed.
    :yield: A temporary text stream and a mapping from encoded to original names,
        or ``(None, {})`` if no column needs encoding.
    :ytype: Tuple[Union[IO[str], None], dict[str, str]]
    """
    encoded_by_name: dict[str, str] = {}
    reserved_names = set()
    with _open_xyz_text(path) as source:
        for line, is_header in _xyz_lines(source):
            if not is_header or "Properties" not in line:
                continue
            if "::" not in line and _TEMP_PREFIX not in line:
                continue
            _, fields = _split_xyz_properties(line)
            for name in fields[::3]:
                if "::" in name:
                    encoded_by_name[name] = ""
                elif name.startswith(_TEMP_PREFIX):
                    reserved_names.add(name)

        if not encoded_by_name:
            yield None, {}
            return

        index = 0
        for name in encoded_by_name:
            while f"{_TEMP_PREFIX}{index}" in reserved_names:
                index += 1
            encoded_by_name[name] = f"{_TEMP_PREFIX}{index}"
            index += 1

        source.seek(0)
        with TemporaryFile(mode="w+t", encoding="utf-8", newline="") as encoded:
            for line, is_header in _xyz_lines(source):
                if is_header and "Properties" in line and "::" in line:
                    span, fields = _split_xyz_properties(line)
                    if span is not None:
                        fields[::3] = [encoded_by_name.get(n, n) for n in fields[::3]]
                        start, end = span
                        line = line[:start] + ":".join(fields) + line[end:]
                encoded.write(line)
            encoded.seek(0)
            # On Windows, TemporaryFile can return a wrapper without __next__.
            stream = getattr(encoded, "file", encoded)
            yield stream, {value: key for key, value in encoded_by_name.items()}


def read(
    filename: Union[str, PurePath, IO], *args: Any, **kwargs: Any
) -> Union[ase.Atoms, List[ase.Atoms]]:
    r"""
    Wrapper around the :func:`ase.io.read` function.

    The wrapper provides a more informative error message in case of failure.
    Additionally, it makes existing calculator results available in ``atoms.info``
    or ``atoms.arrays``, according to ASE's per-configuration/per-atom classification.
    The ``"stress"`` result is converted from Voigt notation to a 3 x 3 matrix.
    If ASE raises a parsing error on an XYZ path, the reader retries with encoded
    names only if the first frame's per-atom ``Properties`` schema contains a name
    with ``::``. Gzip, bzip2, and xz compression are supported. The source file
    is not modified.

    .. warning ::

        Atoms read with this function can NOT be written back to a file with
        :func:`ase.io.write` because of the duplicated keys.

    :param filename: Name of the file to read from or a file descriptor.
    :param \*args: additional positional arguments for :func:`ase.io.read`
    :param \*\*kwargs: additional keyword arguments for :func:`ase.io.read`
    :return: A single :py:class:`ase.Atoms` object or a list of them, matching
        :func:`ase.io.read` for the requested index.
    """
    original_names: dict[str, str] = {}
    hint = ""
    try:
        try:
            frames = ase.io.read(filename, *args, **kwargs)
        except ValueError:
            file_format = args[1] if len(args) > 1 else kwargs.get("format")
            if not isinstance(filename, (str, PurePath)) or file_format not in (
                None,
                "extxyz",
            ):
                raise
            path = Path(filename)
            uncompressed_name, _ = get_compression(str(path))
            suffix = Path(uncompressed_name).suffix.lower()
            if suffix not in (".xyz", ".extxyz") or not path.is_file():
                raise
            if not _first_frame_has_namespaced_properties(path):
                hint = (
                    " No namespaced per-atom property was found in the first frame; "
                    "check later Properties headers for names containing '::'."
                )
                raise
            with _encoded_xyz(path) as (encoded, original_names):
                if encoded is None:
                    raise
                elif len(args) > 1:
                    frames = ase.io.read(
                        encoded, args[0], "extxyz", *args[2:], **kwargs
                    )
                else:
                    frames = ase.io.read(
                        encoded, *args, **{**kwargs, "format": "extxyz"}
                    )
    except Exception as e:
        raise ValueError(f"Failed to read '{filename}' with ASE: {e}{hint}") from e

    # allow access of "special" keys from calculator and `info`/`arrays` dictionary
    frames_to_restore = [frames] if isinstance(frames, ase.Atoms) else frames
    for atoms in frames_to_restore:
        for encoded_name, original_name in original_names.items():
            if encoded_name in atoms.arrays:
                atoms.arrays[original_name] = atoms.arrays.pop(encoded_name)
        if atoms.calc is not None:
            for key, value in atoms.calc.results.items():
                if key in ase.io.extxyz.per_atom_properties:
                    atoms.arrays[key] = value
                elif key in ase.io.extxyz.per_config_properties:
                    if key == "stress":
                        value = voigt_6_to_full_3x3_stress(value)
                    atoms.info[key] = value

    return frames


def read_systems(filename: str) -> List[System]:
    """Store system informations using ase.

    :param filename: name of the file to read
    :return: The systems read from the file
    """
    ase_atoms = read(filename, ":")
    systems = systems_to_torch(ase_atoms, dtype=torch.float64)

    # Add momentum (for FlashMD) if available
    if "momenta" in ase_atoms[0].arrays:
        for system, atoms in zip(systems, ase_atoms, strict=False):
            momentum = TensorMap(
                keys=Labels(["_"], torch.tensor([[0]])),
                blocks=[
                    TensorBlock(
                        values=torch.tensor(
                            atoms.arrays["momenta"], dtype=torch.float64
                        ).unsqueeze(-1),
                        samples=Labels(
                            ["system", "atom"],
                            torch.tensor(
                                [[0, a] for a in range(len(atoms.arrays["momenta"]))]
                            ),
                        ),
                        components=[Labels(["xyz"], torch.arange(3).reshape(-1, 1))],
                        properties=Labels("momentum", torch.tensor([[0]])),
                    )
                ],
            )
            system.add_data("momentum", momentum)

    return systems


def _read_energy_ase(filename: str, key: str) -> List[TensorBlock]:
    """Store energy information in a List of :class:`metatensor.TensorBlock`.

    :param filename: name of the file to read
    :param key: target value key name to be parsed from the file.
    :return: TensorMap containing the energies
    """
    frames = read(filename, ":")

    properties = Labels("energy", torch.tensor([[0]]))

    blocks = []
    for i_system, atoms in enumerate(frames):
        if key not in atoms.info:
            raise ValueError(
                f"energy key {key!r} was not found in system {filename!r} at index "
                f"{i_system}"
            )

        values = torch.tensor([[atoms.info[key]]], dtype=torch.float64)
        samples = Labels(["system"], torch.tensor([[i_system]]))

        block = TensorBlock(
            values=values,
            samples=samples,
            components=[],
            properties=properties,
        )
        blocks.append(block)

    return blocks


def _read_forces_ase(filename: str, key: str = "forces") -> List[TensorBlock]:
    """Store force information in a List of :class:`metatensor.TensorBlock` which can be
    used as ``position`` gradients.

    :param filename: name of the file to read
    :param key: target value key name to be parsed from the file.
    :return: TensorMap containing the forces
    """
    frames = read(filename, ":")

    components = [Labels(["xyz"], torch.arange(3).reshape(-1, 1))]
    properties = Labels("energy", torch.tensor([[0]]))

    blocks = []
    for i_system, atoms in enumerate(frames):
        if key not in atoms.arrays:
            raise ValueError(
                f"forces key {key!r} was not found in system {filename!r} at index "
                f"{i_system}"
            )

        # We store forces as positions gradients which means we invert the sign
        values = -torch.tensor(atoms.arrays[key], dtype=torch.float64)
        values = values.reshape(-1, 3, 1)

        samples = Labels(
            ["sample", "system", "atom"],
            torch.tensor([[0, i_system, a] for a in range(len(values))]),
            assume_unique=True,
        )

        block = TensorBlock(
            values=values,
            samples=samples,
            components=components,
            properties=properties,
        )

        blocks.append(block)

    return blocks


def _read_virial_ase(filename: str, key: str = "virial") -> List[TensorBlock]:
    """Store virial information in a List of :class:`metatensor.TensorBlock` which can
    be used as ``strain`` gradients.

    :param filename: name of the file to read
    :param key: target value key name to be parsed from the file
    :return: TensorMap containing the virial
    """
    return _read_virial_stress_ase(filename=filename, key=key, is_virial=True)


def _read_stress_ase(filename: str, key: str = "stress") -> List[TensorBlock]:
    """Store stress information in a List of :class:`metatensor.TensorBlock` which can
    be used as ``strain`` gradients.

    :param filename: name of the file to read
    :param key: target value key name to be parsed from the file
    :return: TensorMap containing the stress
    """
    return _read_virial_stress_ase(filename=filename, key=key, is_virial=False)


def _read_virial_stress_ase(
    filename: str, key: str, is_virial: bool = True
) -> List[TensorBlock]:
    frames = read(filename, ":")

    samples = Labels(["sample"], torch.tensor([[0]]))
    components = [
        Labels(["xyz_1"], torch.arange(3).reshape(-1, 1)),
        Labels(["xyz_2"], torch.arange(3).reshape(-1, 1)),
    ]
    properties = Labels("energy", torch.tensor([[0]]))

    target_name = "virial" if is_virial else "stress"

    blocks = []
    missing_systems = []
    for i_system, atoms in enumerate(frames):
        if key not in atoms.info:
            # Systems without stress/virial are filled with NaN, which are ignored by
            # the losses and metrics. This allows mixing systems with and without
            # stress/virial in the same dataset.
            missing_systems.append(i_system)
            values = torch.full((3, 3), torch.nan, dtype=torch.float64)
        else:
            values = torch.tensor(atoms.info[key].tolist(), dtype=torch.float64)

        if values.shape == (9,):
            warnings.warn(
                "Found 9-long numerical vector for the stress/virial in system "
                f"{i_system}. Assume a row major format for the conversion into a "
                "3 x 3 matrix.",
                stacklevel=2,
            )
        elif values.shape != (3, 3):
            raise ValueError(
                f"Values in system {i_system} has shape {values.shape}. "
                "Stress/virial must be a 3 x 3 matrix or a 9-long numerical vector."
            )

        values = values.reshape(-1, 3, 3, 1)

        if is_virial:
            values *= -1
        else:  # is stress
            if atoms.cell.volume == 0 and not torch.all(torch.isnan(values)).item():
                raise ValueError(
                    f"system {i_system} has zero cell vectors. Stress can only "
                    "be used if cell is non zero."
                )
            values *= atoms.cell.volume

        block = TensorBlock(
            values=values,
            samples=samples,
            components=components,
            properties=properties,
        )
        blocks.append(block)

    if len(missing_systems) == len(frames):
        raise ValueError(
            f"{target_name} key {key!r} was not found in any system of {filename!r}"
        )
    elif len(missing_systems) > 0:
        logging.warning(
            f"{target_name} key {key!r} was not found in {len(missing_systems)} out "
            f"of {len(frames)} systems of {filename!r}. The {target_name} of these "
            "systems is set to NaN and will be ignored during training."
        )

    return blocks


def read_energy(
    target_name: str, target: DictConfig
) -> Tuple[List[TensorMap], TargetInfo]:
    """Read energy target from an ASE-readable file.

    :param target_name: Name of the target to read.
    :param target: Configuration settings for the target.

    :return: The function returns two outputs:

        1. A list of `TensorMap` objects, each of them being the target for a single
            system.
        2. A `TargetInfo` object containing metadata about the target.

    """
    target_key = target["key"]

    blocks = _read_energy_ase(
        filename=target["read_from"],
        key=target["key"],
    )

    add_position_gradients = False
    if target["forces"]:
        try:
            position_gradients = _read_forces_ase(
                filename=target["forces"]["read_from"],
                key=target["forces"]["key"],
            )
        except Exception:
            logging.warning(f"No forces found in section {target_key!r}.")
            add_position_gradients = False
        else:
            logging.info(
                f"Forces found in section {target_key!r}, "
                "we will use this gradient to train the model"
            )
            for block, position_gradient in zip(
                blocks, position_gradients, strict=True
            ):
                block.add_gradient(parameter="positions", gradient=position_gradient)
            add_position_gradients = True

    if target["stress"] and target["virial"]:
        raise ValueError("Cannot use stress and virial at the same time")

    add_strain_gradients = False

    if target["stress"]:
        try:
            strain_gradients = _read_stress_ase(
                filename=target["stress"]["read_from"],
                key=target["stress"]["key"],
            )
        except Exception:
            logging.warning(f"No stress found in section {target_key!r}.")
            add_strain_gradients = False
        else:
            logging.info(
                f"Stress found in section {target_key!r}, "
                "we will use this gradient to train the model"
            )
            for block, strain_gradient in zip(blocks, strain_gradients, strict=True):
                block.add_gradient(parameter="strain", gradient=strain_gradient)
            add_strain_gradients = True

    if target["virial"]:
        try:
            strain_gradients = _read_virial_ase(
                filename=target["virial"]["read_from"],
                key=target["virial"]["key"],
            )
        except Exception:
            logging.warning(f"No virial found in section {target_key!r}.")
            add_strain_gradients = False
        else:
            logging.info(
                f"Virial found in section {target_key!r}, "
                "we will use this gradient to train the model"
            )
            for block, strain_gradient in zip(blocks, strain_gradients, strict=True):
                block.add_gradient(parameter="strain", gradient=strain_gradient)
            add_strain_gradients = True
    tensor_map_list = [
        TensorMap(
            keys=Labels(["_"], torch.tensor([[0]])),
            blocks=[block],
        )
        for block in blocks
    ]
    target_info = get_energy_target_info(
        target_name, target, add_position_gradients, add_strain_gradients
    )
    return tensor_map_list, target_info


def read_generic(
    target_name: str, target: DictConfig
) -> Tuple[List[TensorMap], TargetInfo]:
    """Read a generic target from an ASE-readable file.

    :param target_name: Name of the target to read.
    :param target: Configuration settings for the target.
    :return: The function returns two outputs:

        1. A list of `TensorMap` objects, each of them being the target for a single
            system.
        2. A `TargetInfo` object containing metadata about the target.

    """
    filename = target["read_from"]
    frames = read(filename, ":")

    # we don't allow ASE to read spherical tensors with more than one irrep,
    # otherwise it's a mess
    if (
        isinstance(target["type"], DictConfig)
        and next(iter(target["type"].keys())) == "spherical"
    ):
        irreps = target["type"]["spherical"]["irreps"]
        if len(irreps) > 1:
            raise ValueError(
                "The metatrain ASE reader does not support reading "
                "spherical tensors with more than one irreducible "
                "representation. Please use the metatensor reader."
            )

    target_info = get_generic_target_info(target_name, target)
    components = target_info.layout.block().components
    properties = target_info.layout.block().properties
    shape_after_samples = target_info.layout.block().shape[1:]
    per_atom = target_info.sample_kind == "atom"
    keys = target_info.layout.keys

    target_key = target["key"]

    tensor_maps = []
    for i_system, atoms in enumerate(frames):
        if (per_atom and target_key not in atoms.arrays) or (
            not per_atom and target_key not in atoms.info
        ):
            raise ValueError(
                f"Target key {target_key!r} was not found in system {filename!r} at "
                f"index {i_system}"
            )

        if per_atom:
            data = atoms.arrays[target_key]
        else:
            data = atoms.info[target_key]

        # here we reshape to allow for more flexibility; this is actually
        # necessary for the `arrays`, which are stored in a 2D array
        values = torch.tensor(data, dtype=torch.float64).reshape(
            [-1] + shape_after_samples
        )

        samples = (
            Labels(
                ["system", "atom"],
                torch.tensor([[i_system, a] for a in range(len(values))]),
                assume_unique=True,
            )
            if per_atom
            else Labels(
                ["system"],
                torch.tensor([[i_system]]),
            )
        )

        block = TensorBlock(
            values=values,
            samples=samples,
            components=components,
            properties=properties,
        )
        tensor_map = TensorMap(
            keys=keys,
            blocks=[block],
        )
        tensor_maps.append(tensor_map)

    return tensor_maps, target_info
