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

from typing import List, Optional, Union

from ge.graph.types import DataType, Format, Placement

__all__: List[str] = [
    "EagerOpExecutionContext",
    "KernelArgs",
    "Shape",
    "StorageFormat",
    "StorageShape",
    "Tensor",
    "TensorPlacement",
]


class Shape:
    """Borrowed view of ``gert::Shape``.

    Returned from ``Tensor.storage_shape`` / ``Tensor.origin_shape``.

    **Constraints**

    - The object is owned by GE runtime; Python code must not store it beyond the
      current ``EagerExecuteOp.execute`` callback.
    - After the parent ``EagerOpExecutionContext`` is invalidated by the bridge,
      property access may raise ``RuntimeError``.
    """

    def get_dim(self, index: int) -> int:
        """Return one dimension by index.

        Raises ``ValueError`` if ``index`` is outside ``[0, dim_num)``.
        """
        ...

    @property
    def dims(self) -> List[int]:
        """Return dimensions as a Python ``List[int]``."""
        ...

    @property
    def dim_num(self) -> int:
        """Return the number of dimensions."""
        ...

    @property
    def size(self) -> int:
        """Return the shape size computed by C++ ``gert::Shape``."""
        ...


class StorageShape:
    """Borrowed view of ``gert::StorageShape``.

    Returned from ``Tensor.shape``.

    **Constraints**

    - The object is owned by GE runtime; Python code must not store it beyond the
      current ``EagerExecuteOp.execute`` callback.
    - Python construction is not exposed in this stage.
    - ``malloc_output_tensor`` accepts ``StorageShape`` objects returned from a
      context-owned ``Tensor``.

    **Example**

        y = ctx.malloc_output_tensor(0, x.shape, x.format, DataType.DT_INT64)
    """

    @property
    def origin_shape(self) -> List[int]:
        """Return origin shape dimensions."""
        ...

    @property
    def storage_shape(self) -> List[int]:
        """Return storage shape dimensions."""
        ...


class StorageFormat:
    """Borrowed view of ``gert::StorageFormat``.

    Returned from ``Tensor.format``.

    **Constraints**

    - The object is owned by GE runtime; Python code must not store it beyond the
      current ``EagerExecuteOp.execute`` callback.
    - Python construction is not exposed in this stage.
    - ``malloc_output_tensor`` accepts ``StorageFormat`` objects returned from a
      context-owned ``Tensor``.

    **Example**

        y = ctx.malloc_output_tensor(0, x.shape, x.format, x.data_type)
    """

    @property
    def origin_format(self) -> Format:
        """Return origin format."""
        ...

    @property
    def storage_format(self) -> Format:
        """Return runtime storage format."""
        ...


class TensorPlacement:
    """Placement enum for ``gert::Tensor`` data.

    This mirrors C++ ``gert::TensorPlacement`` instead of ``ge.graph.types.Placement``.
    """

    ON_DEVICE_HBM: "TensorPlacement"
    ON_HOST: "TensorPlacement"
    FOLLOWING: "TensorPlacement"
    ON_DEVICE_P2P: "TensorPlacement"
    END: "TensorPlacement"


class Tensor:
    """Borrowed view of ``gert::Tensor``.

    Returned by ``EagerOpExecutionContext`` input/output tensor methods.

    **Constraints**

    - Borrowed tensors returned by a context are owned by GE runtime. Use them only
      inside the current ``EagerExecuteOp.execute`` callback.
    - Methods fail with an exception when the underlying C++ API reports an
      unexpected ``nullptr``.
    """

    @property
    def addr(self) -> int:
        """Return the device address as an integer."""
        ...

    @property
    def size(self) -> int:
        """Return tensor byte size."""
        ...

    @property
    def shape(self) -> StorageShape:
        """Return complete ``gert::StorageShape`` view."""
        ...

    @property
    def storage_shape(self) -> Shape:
        """Return the storage shape borrowed view."""
        ...

    @property
    def origin_shape(self) -> Shape:
        """Return the origin shape borrowed view."""
        ...

    @property
    def format(self) -> StorageFormat:
        """Return complete ``gert::StorageFormat`` view."""
        ...

    @property
    def storage_format(self) -> Format:
        """Return runtime storage format as ``ge.graph.types.Format``."""
        ...

    @property
    def origin_format(self) -> Format:
        """Return origin format as ``ge.graph.types.Format``."""
        ...

    @property
    def data_type(self) -> DataType:
        """Return data type as ``ge.graph.types.DataType``."""
        ...

    @property
    def placement(self) -> TensorPlacement:
        """Return tensor data placement as ``TensorPlacement``."""
        ...


class KernelArgs:
    """Borrowed view of ``gert::KernelArgs``.

    Returned by ``EagerOpExecutionContext.malloc_read_only_dev_args`` for kernel
    launch arguments with memory placement information.

    **Constraints**

    - ``args_data`` points to read-only device args memory; do not modify through this
      address.
    - The returned object is context-owned and valid only inside the current
      ``EagerExecuteOp.execute`` callback.
    """

    @property
    def args_data(self) -> int:
        """Return args data address as an integer."""
        ...

    @property
    def args_size(self) -> int:
        """Return args data byte size."""
        ...

    @property
    def placement(self) -> Placement:
        """Return memory placement as ``ge.graph.types.Placement``."""
        ...


class EagerOpExecutionContext:
    """Borrowed view of ``gert::EagerOpExecutionContext``.

    Injected by the GE custom op bridge into ``EagerExecuteOp.execute(ctx)`` for
    querying input/output tensors, allocating output/workspace memory, allocating
    read-only device args, and retrieving the execution stream.

    **Constraints**

    - Use only inside the current ``execute`` callback. The bridge calls
      ``_invalidate()`` in ``finally`` after the callback returns or raises.
    - All ``Tensor`` / ``Shape`` / ``StorageShape`` / ``StorageFormat`` /
      ``KernelArgs`` objects returned from this context share the same validity
      marker and expire with the context.
    - ``get_optional_input_tensor`` represents an underlying ``nullptr`` as
      ``None``. Other unexpected ``nullptr`` results are converted to Python
      exceptions.

    **Example**

        def execute(self, ctx: EagerOpExecutionContext):
            x = ctx.get_input_tensor(0)
            y = ctx.malloc_output_tensor(0, x.shape, x.format, x.data_type)
            launch_kernel(x.addr, y.addr, x.size, stream=ctx.stream)
            return True
    """

    @property
    def stream(self) -> int:
        """Return the execution stream address as an integer."""
        ...

    def get_input_tensor(self, index: int) -> Tensor:
        """Return input tensor by runtime input index.

        Raises ``RuntimeError`` if the underlying C++ API returns ``nullptr``.
        """
        ...

    def get_required_input_tensor(self, ir_index: int) -> Tensor:
        """Return ``REQUIRED_INPUT`` tensor by IR prototype index.

        Raises ``RuntimeError`` if the required input is unavailable.
        """
        ...

    def get_optional_input_tensor(self, ir_index: int) -> Optional[Tensor]:
        """Return ``OPTIONAL_INPUT`` tensor by IR prototype index, or ``None`` if unavailable."""
        ...

    def get_dynamic_input_tensor(self, ir_index: int, relative_index: int) -> Tensor:
        """Return ``DYNAMIC_INPUT`` tensor by IR prototype index and relative index.

        ``relative_index`` is the index inside the instantiated dynamic input group, for
        example ``0..2`` when that dynamic input expands to three inputs. Raises
        ``RuntimeError`` if the tensor is unavailable.
        """
        ...

    def malloc_output_tensor(
        self,
        index: int,
        shape: StorageShape,
        format: StorageFormat,
        dtype: DataType,
    ) -> Tensor:
        """Allocate device memory for one output tensor and initialize its metadata.

        This mirrors C++ ``MallocOutputTensor(size_t, const StorageShape &,
        const StorageFormat &, ge::DataType)``.

        Raises ``RuntimeError`` if allocation or initialization fails. The output tensor
        memory is managed by the context provider and must not be freed by Python code.
        """
        ...

    def make_output_ref_input(self, output_index: int, input_index: int) -> Tensor:
        """Make an output tensor reuse the memory address of an input tensor.

        Raises ``RuntimeError`` if output or input tensor lookup fails.
        """
        ...

    def malloc_workspace(self, size: int) -> int:
        """Allocate device workspace memory and return its address as an integer.

        Raises ``RuntimeError`` if allocation fails.
        """
        ...

    def get_output_tensor(self, index: int) -> Tensor:
        """Return output tensor by output index.

        Raises ``RuntimeError`` if the output tensor is unavailable.
        """
        ...

    def malloc_read_only_dev_args(self, host_args: Union[bytes, bytearray, memoryview]) -> KernelArgs:
        """Copy host args into read-only device args memory and return ``KernelArgs``.

        The host buffer may be released immediately after this call returns; GE handles
        the host-to-device copy before model execution. Raises ``RuntimeError`` on failure.
        """
        ...

    def get_stream(self) -> int:
        """Return the execution stream address as an integer."""
        ...

    def _invalidate(self) -> None:
        """Invalidate this context and all derived borrowed views.

        GE bridge only; user custom op code should not call this method.
        """
        ...
