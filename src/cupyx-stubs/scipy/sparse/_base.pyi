# SPDX-License-Identifier: MPL-2.0
from typing import Literal, overload

import numpy as np
import scipy.sparse as sps
from typing_extensions import Self, TypeIs

import cupy.cuda
from cupy import ndarray
from cupy._core.core import _ToDType as _ToDType

from ._csc import csc_matrix
from ._csr import csr_matrix

# scalar types cupy’s sparse matrices support
type _SpScalar = np.bool | np.float32 | np.float64 | np.complex64 | np.complex128

# constructor inputs all sparse formats accept
type _ToSparse = (
    ndarray
    | _spbase
    | sps.spmatrix[_SpScalar]
    | sps.sparray[_SpScalar, tuple[int, int]]
    | tuple[int, int]
    | tuple[ndarray, tuple[ndarray, ndarray]]
)
# constructor inputs all sparse formats accept, which determine the scalar type
type _ToSparseOf[ScalarT: _SpScalar] = (
    ndarray[tuple[int, int], np.dtype[ScalarT]]
    | _spbase[ScalarT]
    | sps.spmatrix[ScalarT]
    | sps.sparray[ScalarT, tuple[int, int]]
    | tuple[ndarray[tuple[int], np.dtype[ScalarT]], tuple[ndarray, ndarray]]
)

class _spbase[ScalarT: _SpScalar = _SpScalar]:
    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> np.dtype[ScalarT]: ...  # property, so `ScalarT` stays covariant
    @property
    def format(self) -> Literal["csr", "csc", "coo", "dia"]: ...
    def toarray(
        self, order: Literal["C", "F"] | None = None, out: None = None
    ) -> ndarray[tuple[int, int], np.dtype[ScalarT]]: ...
    def copy(self) -> Self: ...
    def tocsr(self, copy: bool = False) -> csr_matrix[ScalarT]: ...
    def tocsc(self, copy: bool = False) -> csc_matrix[ScalarT]: ...
    # subclasses narrow the return type, e.g. CSR ↔ CSC
    def transpose(self, axes: None = None, copy: bool = False) -> _spbase[ScalarT]: ...
    @property
    def T(self) -> _spbase[ScalarT]: ...
    # TODO: overloads to infer the result scalar type (promotion of both operands’ scalar types)
    def __matmul__(self, other: _spbase) -> csr_matrix: ...  # sparse @ sparse is always CSR
    # Doesn’t exist at runtime, but makes this `ArrayLike`,
    # so e.g. `np.sum(mat)` type checks, which works because `numpy` falls back to calling `mat.sum()`.
    def __array__(self) -> np.ndarray[tuple[int, int], np.dtype[ScalarT]]: ...
    @overload
    def __pow__(self, other: Literal[1]) -> Self: ...
    @overload
    def __pow__(self, other: int) -> csr_matrix[ScalarT] | Self: ...  # matrix power via `@`, so CSR unless `other == 1`
    def get(self, stream: cupy.cuda.Stream | None = None) -> sps.spmatrix[ScalarT]: ...

# at runtime a mixin without base class, but all its concrete subclasses are `_spbase`s
class spmatrix[ScalarT: _SpScalar = _SpScalar](_spbase[ScalarT]): ...

def issparse(x: object) -> TypeIs[spmatrix]: ...
