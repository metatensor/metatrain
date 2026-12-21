"""Generate the PySCF references of ``tests/utils/test_field_mse.py``.

    python generate.py

Writes ``reference.json``, with for each system the overlap and Coulomb matrices of
the basis of ``basis.py`` multiplied by the vector ``sin(1), sin(2), ...`` and the
integral of each basis function. Run ``tox -e format`` afterwards to indent the file
as the repository does.
"""

import json

import numpy as np
from basis import BASIS
from pyscf import gto
from pyscf.data.elements import ELEMENTS
from pyscf.gto.ft_ao import ft_ao


SYSTEMS = [
    ([8, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.76, 0.59], [0.0, -0.76, 0.59]]),
    (
        [64, 8, 1, 1],
        [[0.0, 0.0, 0.0], [2.4, 0.1, 0.0], [2.9, 0.9, 0.2], [2.8, -0.7, -0.3]],
    ),
]

pyscf_basis = {
    ELEMENTS[z]: [[angular, *map(list, primitives)] for angular, primitives in shells]
    for z, shells in BASIS.items()
}
references = []
for types, positions in SYSTEMS:
    atoms = [(ELEMENTS[z], p) for z, p in zip(types, positions, strict=True)]
    mol = gto.M(atom=atoms, basis=pyscf_basis, spin=None, unit="Angstrom")
    vector = np.sin(np.arange(1, mol.nao + 1))
    references.append(
        {
            "types": types,
            "positions": positions,
            "overlap": (mol.intor("int1e_ovlp") @ vector).tolist(),
            "coulomb": (mol.intor("int2c2e") @ vector).tolist(),
            "integrals": ft_ao(mol, np.zeros((1, 3)))[0].real.tolist(),
        }
    )
with open("reference.json", "w") as fd:
    json.dump(references, fd)
