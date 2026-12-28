from pathlib import Path
from typing import Dict, List, Optional, Union

import ase
import ase.io
import numpy as np
import torch
from metatensor.torch import TensorMap
from metatomic.torch import ModelCapabilities, System

from metatrain.utils.external_naming import to_external_name

from .writers import Writer, _split_tensormaps


class ASEWriter(Writer):
    """
    Write systems and predictions to an ASE-compatible XYZ file.

    Systems and predictions are converted and written to disk immediately in
    each ``write()`` call, avoiding unbounded memory growth for large datasets.

    :param filename: Path to the output XYZ file.
    :param capabilities: Model capabilities (unused, but matches base signature).
    :param append: If True, append to the existing file, otherwise overwrite.
    """

    def __init__(
        self,
        filename: Union[str, Path],
        capabilities: Optional[
            ModelCapabilities
        ] = None,  # unused, but matches base signature
        append: Optional[bool] = False,  # unused, but matches base signature
    ):
        super().__init__(filename, capabilities, append)
        self._first = True

    def write(self, systems: List[System], predictions: Dict[str, TensorMap]) -> None:
        """
        Convert systems and predictions to ASE Atoms and write to disk immediately.

        :param systems: List of systems to write.
        :param predictions: Dictionary of TensorMaps with predictions for the systems.
        """
        cpu_systems = [system.to("cpu").to(torch.float64) for system in systems]
        per_system_preds = _split_tensormaps(cpu_systems, predictions)

        frames = []
        for system, system_predictions in zip(
            cpu_systems, per_system_preds, strict=True
        ):
            info = {}
            arrays = {}
            for target_name, target_map in system_predictions.items():
                if len(target_map.keys) != 1:
                    raise ValueError(
                        "Only single-block `TensorMap`s can be "
                        "written to xyz files for the moment."
                    )
                block = target_map.block()
                if "atom" in block.samples.names:
                    # save inside arrays
                    values = block.values.detach().cpu().numpy()
                    arrays[target_name] = values.reshape(values.shape[0], -1)
                    # reshaping because `arrays` only accepts 2D arrays
                else:
                    # save inside info
                    if block.values.numel() == 1:
                        info[target_name] = block.values.item()
                    else:
                        info[target_name] = (
                            block.values.detach().cpu().numpy().squeeze(0)
                        )
                        # squeeze the sample dimension, which corresponds to the system

                for gradient_name, gradient_block in block.gradients():
                    # we assume that gradients are always an array, never a scalar
                    internal_name = f"{target_name}_{gradient_name}_gradients"
                    assert self.capabilities is not None
                    external_name = to_external_name(
                        internal_name, self.capabilities.outputs
                    )

                    if "forces" in external_name:
                        arrays[external_name] = (
                            # squeeze the property dimension
                            -gradient_block.values.detach().cpu().squeeze(-1).numpy()
                        )
                    elif "virial" in external_name:
                        # in this case, we write both the virial and the stress
                        external_name_virial = external_name
                        external_name_stress = external_name.replace("virial", "stress")
                        strain_derivatives = (
                            # squeeze the property dimension
                            gradient_block.values.detach().cpu().squeeze(-1).numpy()
                        )
                        if not torch.any(system.cell != 0):
                            strain_derivatives = np.full(
                                strain_derivatives.shape, np.nan
                            )
                        cell_volume = torch.det(system.cell).item()
                        if cell_volume == 0:
                            strain_derivatives = np.full(
                                strain_derivatives.shape, np.nan
                            )
                        info[external_name_virial] = -strain_derivatives
                        info[external_name_stress] = strain_derivatives / cell_volume
                    else:
                        info[external_name] = (
                            # squeeze the property dimension
                            gradient_block.values.detach().cpu().squeeze(-1).numpy()
                        )

            atoms = ase.Atoms(
                symbols=system.types.numpy(),
                positions=system.positions.detach().numpy(),
                info=info,
            )

            # assign cell and pbcs
            if torch.any(system.cell != 0):
                atoms.pbc = True
                atoms.cell = system.cell.detach().cpu().numpy()

            # assign arrays
            # Metatrain uses "::" in target names often, but ":" is a special
            # character in the extxyz format. Replace "::" with "__". When reading
            # with the metatrain reader, we undo this change.
            xyz_arrays = {}
            for name, array in arrays.items():
                if (name := name.replace("::", "__")) in xyz_arrays:
                    raise ValueError(
                        f"Both {name} and {name.replace('__', '::')} targets"
                        f" are per-atom properties, and their names clash when"
                        f" written to an xyz file."
                    )
                xyz_arrays[name] = array
            atoms.arrays.update(xyz_arrays)

            frames.append(atoms)

        if self._first:
            ase.io.write(self.filename, frames)
            self._first = False
        else:
            ase.io.write(self.filename, frames, append=True)

    def finish(self) -> None:
        """No-op: all data is written in ``write()``."""
        pass
