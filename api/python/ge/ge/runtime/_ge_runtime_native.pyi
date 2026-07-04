# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

from typing import List, overload

from ge.graph.types import DataType, Format, Placement

__all__: List[str] = [
    "ExpandDimsType",
    "KernelArgs",
    "Shape",
    "StorageFormat",
    "StorageShape",
    "Tensor",
    "TensorPlacement",
]


class TensorPlacement:
    """Placement enum for ``gert::Tensor`` data."""

    ON_DEVICE_HBM: "TensorPlacement"
    ON_HOST: "TensorPlacement"
    FOLLOWING: "TensorPlacement"
    ON_DEVICE_P2P: "TensorPlacement"
    END: "TensorPlacement"


class Shape:
    """Python view of ``gert::Shape``."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, dims: List[int]) -> None: ...

    @property
    def dims(self) -> List[int]: ...

    @property
    def dim_num(self) -> int: ...

    @property
    def size(self) -> int: ...

    def is_scalar(self) -> bool: ...

    def get_dim(self, index: int) -> int: ...

    def set_dim(self, index: int, value: int) -> None: ...

    def append_dim(self, value: int) -> "Shape": ...

    def set_scalar(self) -> None: ...


class StorageShape:
    """Python view of ``gert::StorageShape``."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, origin_shape: List[int], storage_shape: List[int]) -> None: ...

    @property
    def origin_shape(self) -> Shape: ...

    @property
    def storage_shape(self) -> Shape: ...


class ExpandDimsType:
    """Python view of ``gert::ExpandDimsType``."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, rule: str) -> None: ...

    @overload
    def __init__(self, rule: int) -> None: ...

    @property
    def full_size(self) -> int: ...

    def is_expand_index(self, index: int) -> bool: ...

    def set_expand_index(self, index: int) -> None: ...

    def expand(self, shape: Shape) -> Shape: ...

    def expand_inplace(self, shape: Shape) -> int: ...


class StorageFormat:
    """Python view of ``gert::StorageFormat``."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(
        self,
        origin_format: Format,
        storage_format: Format,
        expand_dims_type: ExpandDimsType,
    ) -> None: ...

    @property
    def origin_format(self) -> Format: ...

    @property
    def storage_format(self) -> Format: ...

    @property
    def expand_dims_type(self) -> ExpandDimsType: ...

    def set_origin_format(self, value: Format) -> None: ...

    def set_storage_format(self, value: Format) -> None: ...

    def set_expand_dims_type(self, value: ExpandDimsType) -> None: ...


class Tensor:
    """Python view of ``gert::Tensor``."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(
        self,
        shape: StorageShape,
        format: StorageFormat,
        data_type: DataType,
    ) -> None: ...

    @overload
    def __init__(
        self,
        shape: StorageShape,
        format: StorageFormat,
        placement: TensorPlacement,
        data_type: DataType,
        addr: int,
    ) -> None: ...

    @property
    def addr(self) -> int: ...

    @property
    def size(self) -> int: ...

    @property
    def shape_size(self) -> int: ...

    @property
    def shape(self) -> StorageShape: ...

    @property
    def origin_shape(self) -> Shape: ...

    @property
    def storage_shape(self) -> Shape: ...

    @property
    def format(self) -> StorageFormat: ...

    @property
    def storage_format(self) -> Format: ...

    @property
    def origin_format(self) -> Format: ...

    @property
    def expand_dims_type(self) -> ExpandDimsType: ...

    @property
    def data_type(self) -> DataType: ...

    @property
    def placement(self) -> TensorPlacement: ...


class KernelArgs:
    """Python view of ``gert::KernelArgs``."""

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(self, args_data: int, args_size: int, placement: Placement) -> None: ...

    @property
    def args_data(self) -> int: ...

    @property
    def args_size(self) -> int: ...

    @property
    def placement(self) -> Placement: ...
