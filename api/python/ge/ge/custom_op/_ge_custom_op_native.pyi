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

from ge.graph.types import DataType
from ge.runtime import KernelArgs, StorageFormat, StorageShape, Tensor

__all__: List[str] = [
    "EagerOpExecutionContext",
]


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
            launch_kernel(x.addr, y.addr, x.size, stream=ctx.get_stream())
            return True
    """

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
