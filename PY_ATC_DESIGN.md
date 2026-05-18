# PY_ATC_DESIGN.md — pyatc 模块详细设计

## 1. 模块定位与目标用户

### 1.1 定位

`ge.pyatc` 是 pyge（`ge-py` 包）的子模块，为纯 Python 用户提供与 ATC 命令行工具等效的离线模型编译能力。模块提供两种调用模式：

- **CLI 封装模式**：通过 subprocess 调用 `atc.bin`，覆盖 ATC 全部功能
- **API 模式**：直接调用 C++ 接口（`aclgrphBuild*`），无需启动外部进程

### 1.2 目标用户

- 使用 Python 进行 AI 模型开发和部署的工程师
- 不熟悉 C++ 和命令行工具的数据科学家
- 需要在 Python 管线中集成模型编译的 MLOps 工程师

### 1.3 设计原则

1. **Pythonic API**：使用 dataclass、Enum、类型注解，IDE 友好
2. **最小惊讶**：API 命名和行为与 ATC 命令行保持一致性
3. **渐进式复杂度**：简单场景一行代码搞定，复杂场景提供完整控制
4. **复用现有基础设施**：基于现有 `offline_compile` 模块和 C wrapper 模式扩展

---

## 2. 模块目录结构

```
api/python/ge/ge/pyatc/
├── __init__.py            # 公共 API 导出
├── enums.py               # 枚举类型定义
├── atc_options.py         # AtcOptions 参数配置类
├── errors.py              # 异常层级
├── validators.py          # 参数校验逻辑
├── compiler.py            # CLI 模式编译器（PyAtcCompiler）
├── api_compiler.py        # API 模式编译器（ApiAtcCompiler）
├── converter.py           # 模型转换和查看功能
└── _capi/
    ├── __init__.py
    └── pyatc_wrapper.py   # 新增 C API 的 ctypes 声明（可选）
```

---

## 3. 核心类和接口设计

### 3.1 枚举类型（enums.py）

```python
from enum import Enum

class FrameworkType(Enum):
    """前端框架类型。"""
    CAFFE = 0
    MINDSPORE = 1
    TENSORFLOW = 3
    ONNX = 5

class RunMode(Enum):
    """ATC 运行模式。"""
    GEN_OM_MODEL = 0          # 生成离线模型
    MODEL_TO_JSON = 1         # 模型转 JSON
    ONLY_PRE_CHECK = 3        # 仅预检查
    PBTXT_TO_JSON = 5         # pbtxt 转 JSON
    DISPLAY_OM_INFO = 6       # 显示模型信息
    GEN_OM2_MODEL = 7         # OM2 格式
    GEN_EXE_OM = 10           # 生成 exe-om
    GEN_EXE_OM_FOR_NANO = 30  # Nano 芯片

class PrecisionMode(Enum):
    """精度模式。"""
    FORCE_FP16 = "force_fp16"
    FORCE_FP32 = "force_fp32"
    ALLOW_MIX_PRECISION = "allow_mix_precision"
    ALLOW_FP32_TO_FP16 = "allow_fp32_to_fp16"
    MUST_KEEP_ORIGIN_DTYPE = "must_keep_origin_dtype"
    ALLOW_MIX_PRECISION_FP16 = "allow_mix_precision_fp16"
    ALLOW_MIX_PRECISION_BF16 = "allow_mix_precision_bf16"
    ALLOW_FP32_TO_BF16 = "allow_fp32_to_bf16"
    CUBE_FP16IN_FP32OUT = "cube_fp16in_fp32out"

class PrecisionModeV2(Enum):
    """精度模式 V2。"""
    FP16 = "fp16"
    ORIGIN = "origin"
    CUBE_FP16IN_FP32OUT = "cube_fp16in_fp32out"
    MIXED_FLOAT16 = "mixed_float16"
    MIXED_BFLOAT16 = "mixed_bfloat16"
    CUBE_HIF8 = "cube_hif8"
    MIXED_HIF8 = "mixed_hif8"

class OpSelectImplMode(Enum):
    """算子实现选择模式。"""
    HIGH_PRECISION = "high_precision"
    HIGH_PERFORMANCE = "high_performance"
    HIGH_PRECISION_FOR_ALL = "high_precision_for_all"
    HIGH_PERFORMANCE_FOR_ALL = "high_performance_for_all"

class BufferOptimize(Enum):
    """缓冲优化模式。"""
    L1_OPTIMIZE = "l1_optimize"
    L2_OPTIMIZE = "l2_optimize"
    OFF = "off"

class CoreType(Enum):
    """核心类型。"""
    AI_CORE = "AiCore"
    VECTOR_CORE = "VectorCore"

class LogLevel(Enum):
    """日志级别。"""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    NULL = "null"

class OpDebugLevel(Enum):
    """算子调试级别。"""
    CLOSE = 0
    OPEN_TBE = 1
    OPEN_CCEC = 2
    KEEP_KERNEL = 3
    KEEP_KERNEL_AND_CCE = 4

class CompilerCacheMode(Enum):
    """算子编译缓存模式。"""
    ENABLE = "enable"
    DISABLE = "disable"
    FORCE = "force"

class ShapeBuildMode(Enum):
    """Shape 泛化构建模式。"""
    SHAPE_GENERALIZED = "shape_generalized"
    SHAPE_PRECISE = "shape_precise"

class ExternalWeight(Enum):
    """外部权重模式。"""
    IN_OM = "0"
    TO_FILE = "1"
    ALL_IN_ONE_FILE = "2"

class DeterministicLevel(Enum):
    """确定性级别。"""
    OFF = "0"
    ON = "1"
    STRONG_CONSISTENCY = "2"

class AtomicCleanPolicy(Enum):
    """原子清理策略。"""
    CENTRALIZED = "0"
    SEPARATE = "1"
```

### 3.2 参数配置类（atc_options.py）

```python
from dataclasses import dataclass, field
from typing import Optional, Dict, List

from .enums import (
    FrameworkType, RunMode, PrecisionMode, PrecisionModeV2,
    OpSelectImplMode, BufferOptimize, CoreType, LogLevel,
    OpDebugLevel, CompilerCacheMode, ShapeBuildMode,
    ExternalWeight, DeterministicLevel, AtomicCleanPolicy,
)

@dataclass
class AtcOptions:
    """ATC 编译选项，字段与 atc 命令行参数一一对应。

    必填字段通过构造函数传入，可选字段有默认值（None 表示不传该参数）。
    """

    # === 必填参数 ===
    soc_version: str                      # SoC 版本（如 "Ascend910B1"）
    output: str                           # 输出文件路径（不含 .om 后缀）

    # === 模型相关 ===
    model: Optional[str] = None           # 模型文件路径
    framework: Optional[FrameworkType] = None  # 前端框架类型
    weight: Optional[str] = None          # 权重文件路径（Caffe 必填）
    mode: RunMode = RunMode.GEN_OM_MODEL  # 运行模式
    om: Optional[str] = None              # 用于转 JSON 的 OM 文件
    json: Optional[str] = None            # JSON 输出文件
    singleop: Optional[str] = None        # 单算子 JSON 定义文件

    # === 输入配置 ===
    input_shape: Optional[str] = None     # 输入 shape，格式: "name:n,c,h,w;..."
    input_hint_shape: Optional[str] = None  # 动态输入 shape hint
    input_format: Optional[str] = None    # 输入格式（NCHW/NHWC）
    input_fp16_nodes: Optional[str] = None  # FP16 输入节点列表
    dynamic_batch_size: Optional[str] = None  # 动态 batch size
    dynamic_image_size: Optional[str] = None  # 动态图片尺寸
    dynamic_dims: Optional[str] = None    # 动态维度

    # === 输出配置 ===
    output_type: Optional[str] = None     # 输出数据类型
    out_nodes: Optional[str] = None       # 输出节点
    check_report: str = "check_result.json"  # 预检查报告文件

    # === 精度配置 ===
    precision_mode: Optional[PrecisionMode] = None
    precision_mode_v2: Optional[PrecisionModeV2] = None
    op_precision_mode: Optional[str] = None  # 算子精度模式配置文件
    modify_mixlist: Optional[str] = None     # 混合精度配置文件
    keep_dtype: Optional[str] = None         # 精度保持配置文件
    customize_dtypes: Optional[str] = None   # 自定义数据类型配置
    allow_hf32: Optional[str] = None         # HF32 使能

    # === 性能优化 ===
    op_select_implmode: Optional[OpSelectImplMode] = None
    optypelist_for_implmode: Optional[str] = None
    buffer_optimize: BufferOptimize = BufferOptimize.L2_OPTIMIZE
    core_type: CoreType = CoreType.AI_CORE
    aicore_num: Optional[str] = None
    enable_small_channel: str = "0"
    enable_single_stream: Optional[str] = None
    ac_parallel_enable: str = "0"
    tiling_schedule_optimize: str = "0"
    oo_level: str = "O3"

    # === 融合与算子 ===
    fusion_switch_file: Optional[str] = None
    enable_scope_fusion_passes: Optional[str] = None
    insert_op_conf: Optional[str] = None    # AIPP 配置文件
    op_name_map: Optional[str] = None       # 自定义算子名映射

    # === 权重和稀疏 ===
    enable_compress_weight: str = "false"
    enable_attr_compression: str = "true"
    compress_weight_conf: Optional[str] = None
    compression_optimize_conf: Optional[str] = None
    sparsity: int = 0
    external_weight: ExternalWeight = ExternalWeight.IN_OM
    is_weight_clip: str = "1"

    # === 内存配置 ===
    disable_reuse_memory: int = 0
    atomic_clean_policy: AtomicCleanPolicy = AtomicCleanPolicy.CENTRALIZED

    # === 确定性 ===
    deterministic: str = "0"
    deterministic_level: DeterministicLevel = DeterministicLevel.OFF

    # === 调试配置 ===
    log: LogLevel = LogLevel.NULL
    op_debug_level: OpDebugLevel = OpDebugLevel.CLOSE
    debug_dir: Optional[str] = None
    op_debug_config: Optional[str] = None
    op_compiler_cache_dir: Optional[str] = None
    op_compiler_cache_mode: CompilerCacheMode = CompilerCacheMode.DISABLE
    dump_mode: str = "0"
    shape_generalized_build_mode: ShapeBuildMode = ShapeBuildMode.SHAPE_PRECISE
    quant_dumpable: Optional[str] = None
    status_check: str = "0"
    display_model_info: str = "0"
    save_original_model: Optional[str] = None

    # === 环境配置 ===
    device_id: str = "0"
    target: Optional[str] = None
    virtual_type: int = 0
    host_env_os: Optional[str] = None
    host_env_cpu: Optional[str] = None
    cluster_config: Optional[str] = None
    mdl_bank_path: Optional[str] = None
    op_bank_path: Optional[str] = None

    # === 量化 ===
    cal_conf: Optional[str] = None

    def to_cli_args(self) -> List[str]:
        """将选项转换为 atc 命令行参数列表。

        Returns:
            命令行参数列表，如 ["--model", "xxx.onnx", "--soc_version", "Ascend910B1", ...]
        """
        args = []
        # 参数名到字段名的映射和序列化逻辑
        # ...（具体实现见 compiler.py）
        return args

    def to_build_options(self) -> Dict[str, str]:
        """将选项转换为 API 模式的 build_options 字典。

        Returns:
            适合传给 aclgrphBuildInitialize / aclgrphBuildModel 的选项字典
        """
        options = {}
        # ATC 参数到 ge.* 选项的映射
        # ...（具体实现见 api_compiler.py）
        return options
```

### 3.3 异常层级（errors.py）

```python
class AtcError(Exception):
    """pyatc 模块的基础异常。"""
    pass

class AtcParamError(AtcError):
    """参数校验失败。"""
    def __init__(self, param_name: str, reason: str):
        self.param_name = param_name
        self.reason = reason
        super().__init__(f"参数 '{param_name}' 校验失败: {reason}")

class AtcCompileError(AtcError):
    """模型编译失败。"""
    def __init__(self, return_code: int, stderr: str = "", detail: str = ""):
        self.return_code = return_code
        self.stderr = stderr
        self.detail = detail
        msg = f"模型编译失败 (返回码: {return_code})"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)

class AtcRuntimeError(AtcError):
    """运行时错误（如 atc.bin 未找到）。"""
    pass

class AtcTimeoutError(AtcError):
    """编译超时。"""
    def __init__(self, timeout: int):
        self.timeout = timeout
        super().__init__(f"模型编译超时 ({timeout}s)")
```

### 3.4 参数校验器（validators.py）

```python
from typing import Optional
from .atc_options import AtcOptions
from .enums import FrameworkType, RunMode
from .errors import AtcParamError

def validate_options(opts: AtcOptions, mode: str = "cli") -> None:
    """校验 AtcOptions 参数的合法性。

    Args:
        opts: 待校验的选项对象
        mode: "cli" 或 "api"，影响校验规则

    Raises:
        AtcParamError: 参数不合法时抛出
    """
    # 必填字段校验
    if not opts.soc_version:
        raise AtcParamError("soc_version", "SoC 版本不能为空")

    if not opts.output:
        raise AtcParamError("output", "输出路径不能为空")

    # 按运行模式校验
    if opts.mode == RunMode.GEN_OM_MODEL:
        _validate_compile_mode(opts)
    elif opts.mode == RunMode.MODEL_TO_JSON:
        _validate_convert_mode(opts)
    elif opts.mode == RunMode.ONLY_PRE_CHECK:
        _validate_compile_mode(opts)  # 预检查与编译模式参数一致
    elif opts.mode == RunMode.DISPLAY_OM_INFO:
        _validate_display_mode(opts)

    # 互斥参数校验
    _validate_mutex_params(opts)

    # 框架相关校验
    _validate_framework_params(opts)

def _validate_compile_mode(opts: AtcOptions) -> None:
    """编译模式参数校验。"""
    if not opts.model:
        raise AtcParamError("model", "编译模式需要指定模型文件")
    if opts.framework is None:
        raise AtcParamError("framework", "编译模式需要指定框架类型")
    if opts.framework == FrameworkType.CAFFE and not opts.weight:
        raise AtcParamError("weight", "Caffe 框架需要指定权重文件")

def _validate_convert_mode(opts: AtcOptions) -> None:
    """模型转换模式参数校验。"""
    if not opts.om:
        raise AtcParamError("om", "转换模式需要指定 OM 文件")
    if not opts.json:
        raise AtcParamError("json", "转换模式需要指定 JSON 输出文件")

def _validate_display_mode(opts: AtcOptions) -> None:
    """模型信息展示模式参数校验。"""
    if not opts.om:
        raise AtcParamError("om", "展示模式需要指定 OM 文件")

def _validate_mutex_params(opts: AtcOptions) -> None:
    """互斥参数校验。"""
    dynamic_params = [
        opts.dynamic_batch_size,
        opts.dynamic_image_size,
        opts.dynamic_dims,
    ]
    set_count = sum(1 for p in dynamic_params if p is not None)
    if set_count > 1:
        raise AtcParamError(
            "dynamic_batch_size/dynamic_image_size/dynamic_dims",
            "dynamic_batch_size、dynamic_image_size 和 dynamic_dims 只能设置一个"
        )

def _validate_framework_params(opts: AtcOptions) -> None:
    """框架相关参数校验。"""
    if opts.framework in (FrameworkType.CAFFE, FrameworkType.TENSORFLOW, FrameworkType.ONNX):
        # Caffe/TF/ONNX 需要指定 input_shape
        pass  # input_shape 非必填，但推荐
```

### 3.5 CLI 模式编译器（compiler.py）

```python
import os
import subprocess
import shutil
from typing import Optional

from .atc_options import AtcOptions
from .enums import RunMode
from .errors import AtcCompileError, AtcRuntimeError, AtcTimeoutError

class CompileResult:
    """编译结果。"""

    def __init__(self, return_code: int, stdout: str, stderr: str,
                 output_file: Optional[str] = None):
        self.return_code = return_code
        self.stdout = stdout
        self.stderr = stderr
        self.output_file = output_file
        self.success = return_code == 0

    def __bool__(self) -> bool:
        return self.success

    def __repr__(self) -> str:
        status = "success" if self.success else "failed"
        return f"CompileResult({status}, return_code={self.return_code})"


class PyAtcCompiler:
    """CLI 模式编译器，通过 subprocess 调用 atc.bin。

    使用示例::

        compiler = PyAtcCompiler()
        result = compiler.compile(opts)
        if result:
            print(f"编译成功: {result.output_file}")
    """

    def __init__(self, atc_path: Optional[str] = None):
        """初始化编译器。

        Args:
            atc_path: atc.bin 的路径。如果不指定，自动从环境变量推断。
        """
        self._atc_path = atc_path or self._find_atc_binary()

    @staticmethod
    def _find_atc_binary() -> str:
        """从环境变量推断 atc.bin 路径。

        搜索策略:
        1. $ASCEND_HOME_PATH/atc/bin/atc.bin
        2. $ASCEND_HOME_PATH/atc/bin/atc
        3. which atc.bin
        4. which atc

        Returns:
            atc.bin 的绝对路径

        Raises:
            AtcRuntimeError: 找不到 atc.bin
        """
        # 策略 1: ASCEND_HOME_PATH
        ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
        if ascend_home:
            candidates = [
                os.path.join(ascend_home, "atc", "bin", "atc.bin"),
                os.path.join(ascend_home, "atc", "bin", "atc"),
            ]
            for candidate in candidates:
                if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                    return candidate

        # 策略 2: which 查找
        for name in ("atc.bin", "atc"):
            found = shutil.which(name)
            if found:
                return found

        raise AtcRuntimeError(
            "找不到 atc.bin。请设置 ASCEND_HOME_PATH 环境变量或通过 atc_path 参数指定路径"
        )

    def compile(self, opts: AtcOptions, timeout: Optional[int] = None) -> CompileResult:
        """编译模型。

        Args:
            opts: 编译选项
            timeout: 超时时间（秒），None 表示不超时

        Returns:
            CompileResult 编译结果

        Raises:
            AtcParamError: 参数校验失败
            AtcTimeoutError: 编译超时
            AtcRuntimeError: atc.bin 执行异常
        """
        from .validators import validate_options
        validate_options(opts, mode="cli")

        args = self._build_cli_args(opts)

        try:
            proc = subprocess.run(
                [self._atc_path] + args,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise AtcTimeoutError(timeout)
        except FileNotFoundError:
            raise AtcRuntimeError(f"atc.bin 不存在: {self._atc_path}")

        output_file = None
        if proc.returncode == 0:
            output_file = self._resolve_output_file(opts)

        result = CompileResult(
            return_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            output_file=output_file,
        )

        if not result.success:
            detail = self._extract_error_detail(proc.stderr)
            raise AtcCompileError(proc.returncode, proc.stderr, detail)

        return result

    def convert_to_json(self, om_file: str, json_file: str,
                        timeout: Optional[int] = None) -> CompileResult:
        """将 OM 模型转换为 JSON。

        Args:
            om_file: OM 文件路径
            json_file: JSON 输出文件路径
            timeout: 超时时间（秒）

        Returns:
            CompileResult 转换结果
        """
        opts = AtcOptions(
            soc_version="",
            output=json_file,
            om=om_file,
            json=json_file,
            mode=RunMode.MODEL_TO_JSON,
        )
        # JSON 转换模式不需要 soc_version 和 model，跳过部分校验
        args = self._build_cli_args(opts)
        # ... subprocess 调用逻辑

    def display_info(self, om_file: str,
                     timeout: Optional[int] = None) -> CompileResult:
        """显示 OM 模型详细信息。

        Args:
            om_file: OM 文件路径
            timeout: 超时时间（秒）

        Returns:
            CompileResult 结果
        """
        # mode=6, 设置 om 和 display_model_info="1"
        ...

    def pre_check(self, opts: AtcOptions,
                  timeout: Optional[int] = None) -> CompileResult:
        """仅执行预检查，不生成模型。

        Args:
            opts: 编译选项
            timeout: 超时时间（秒）

        Returns:
            CompileResult 预检查结果
        """
        opts.mode = RunMode.ONLY_PRE_CHECK
        return self.compile(opts, timeout=timeout)

    @staticmethod
    def _build_cli_args(opts: AtcOptions) -> list:
        """将 AtcOptions 转换为命令行参数列表。

        Args:
            opts: 编译选项

        Returns:
            命令行参数列表
        """
        args = []
        _MAPPING = {
            # (字段名, CLI 参数名, 是否必传, 转换函数)
            # 转换函数 None 表示直接 str()
        }

        # mode
        args.extend(["--mode", str(opts.mode.value)])

        # model
        if opts.model:
            args.extend(["--model", opts.model])

        # framework
        if opts.framework is not None:
            args.extend(["--framework", str(opts.framework.value)])

        # soc_version
        if opts.soc_version:
            args.extend(["--soc_version", opts.soc_version])

        # output
        args.extend(["--output", opts.output])

        # weight
        if opts.weight:
            args.extend(["--weight", opts.weight])

        # 输入参数
        if opts.input_shape:
            args.extend(["--input_shape", opts.input_shape])
        if opts.input_format:
            args.extend(["--input_format", opts.input_format])
        if opts.input_fp16_nodes:
            args.extend(["--input_fp16_nodes", opts.input_fp16_nodes])
        if opts.dynamic_batch_size:
            args.extend(["--dynamic_batch_size", opts.dynamic_batch_size])
        if opts.dynamic_image_size:
            args.extend(["--dynamic_image_size", opts.dynamic_image_size])
        if opts.dynamic_dims:
            args.extend(["--dynamic_dims", opts.dynamic_dims])

        # 输出参数
        if opts.output_type:
            args.extend(["--output_type", opts.output_type])
        if opts.out_nodes:
            args.extend(["--out_nodes", opts.out_nodes])

        # 精度参数
        if opts.precision_mode is not None:
            args.extend(["--precision_mode", opts.precision_mode.value])
        if opts.precision_mode_v2 is not None:
            args.extend(["--precision_mode_v2", opts.precision_mode_v2.value])
        if opts.op_precision_mode:
            args.extend(["--op_precision_mode", opts.op_precision_mode])
        if opts.modify_mixlist:
            args.extend(["--modify_mixlist", opts.modify_mixlist])
        if opts.keep_dtype:
            args.extend(["--keep_dtype", opts.keep_dtype])
        if opts.customize_dtypes:
            args.extend(["--customize_dtypes", opts.customize_dtypes])

        # 性能优化
        if opts.op_select_implmode is not None:
            args.extend(["--op_select_implmode", opts.op_select_implmode.value])
        if opts.optypelist_for_implmode:
            args.extend(["--optypelist_for_implmode", opts.optypelist_for_implmode])
        args.extend(["--buffer_optimize", opts.buffer_optimize.value])
        args.extend(["--core_type", opts.core_type.value])
        if opts.aicore_num:
            args.extend(["--aicore_num", opts.aicore_num])

        # 融合
        if opts.fusion_switch_file:
            args.extend(["--fusion_switch_file", opts.fusion_switch_file])
        if opts.enable_scope_fusion_passes:
            args.extend(["--enable_scope_fusion_passes", opts.enable_scope_fusion_passes])
        if opts.insert_op_conf:
            args.extend(["--insert_op_conf", opts.insert_op_conf])

        # ... 其他参数类似

        # 日志
        args.extend(["--log", opts.log.value])

        return args

    @staticmethod
    def _resolve_output_file(opts: AtcOptions) -> str:
        """推断输出文件路径。

        ATC 会根据 mode 自动添加后缀：
        - mode=0: .om
        - mode=30: .exeom
        """
        suffix_map = {
            RunMode.GEN_OM_MODEL: ".om",
            RunMode.GEN_OM2_MODEL: ".om",
            RunMode.GEN_EXE_OM: ".om",
            RunMode.GEN_EXE_OM_FOR_NANO: ".exeom",
        }
        suffix = suffix_map.get(opts.mode, ".om")
        return opts.output + suffix

    @staticmethod
    def _extract_error_detail(stderr: str) -> str:
        """从 stderr 提取关键错误信息。

        ATC 的错误输出通常包含 [ERROR] 标记和错误码。
        """
        lines = stderr.strip().split("\n")
        error_lines = [l for l in lines if "[ERROR]" in l or "Error" in l]
        if error_lines:
            return error_lines[-1].strip()
        return ""
```

### 3.6 API 模式编译器（api_compiler.py）

```python
from typing import Optional, Dict

from ge.graph.graph import Graph
from ge.offline_compile import (
    build_initialize,
    build_model,
    save_model,
    build_finalize,
    ModelBuffer,
)

from .atc_options import AtcOptions
from .errors import AtcCompileError, AtcParamError

# ATC 参数到 ge.* 内部选项的映射表
_ATC_TO_GE_OPTIONS = {
    "soc_version": "ge.socVersion",
    "precision_mode": "ge.exec.precision_mode",
    "precision_mode_v2": "ge.exec.precision_mode_v2",
    "op_select_implmode": "ge.opSelectImplmode",
    "buffer_optimize": "ge.bufferOptimize",
    "enable_compress_weight": "ge.enableCompressWeight",
    "fusion_switch_file": "ge.fusionSwitchFile",
    "core_type": "ge.coreType",
    "aicore_num": "ge.aicoreNum",
    "atomic_clean_policy": "ge.atomicCleanPolicy",
    "external_weight": "ge.externalWeight",
    "deterministic": "ge.deterministic",
    "deterministic_level": "ge.deterministicLevel",
    "op_debug_level": "ge.opDebugLevel",
    "op_compiler_cache_dir": "ge.op_compiler_cache_dir",
    "op_compiler_cache_mode": "ge.op_compiler_cache_mode",
    "disable_reuse_memory": "ge.exec.disableReuseMemory",
    "shape_generalized_build_mode": "ge.shape_generalized_build_mode",
    "enable_small_channel": "ge.enableSmallChannel",
    "enable_single_stream": "ge.enableSingleStream",
    "sparsity": "ge.enableSparseMatrixWeight",
    "weight_clip": "ge.is_weight_clip",
}


class ApiAtcCompiler:
    """API 模式编译器，直接调用 C++ 接口编译模型。

    适用于已有 ge.Graph 对象的场景，无需启动外部进程。

    使用示例::

        compiler = ApiAtcCompiler()
        compiler.initialize({"ge.socVersion": "Ascend910B1"})
        model = compiler.build(graph)
        compiler.save("output_model", model)
        compiler.finalize()
    """

    _initialized = False

    def initialize(self, global_options: Optional[Dict[str, str]] = None) -> None:
        """初始化编译环境。

        Args:
            global_options: 全局编译选项，如 {"ge.socVersion": "Ascend910B1"}
        """
        build_initialize(global_options)
        self._initialized = True

    def build(self, graph: Graph,
              build_options: Optional[Dict[str, str]] = None) -> ModelBuffer:
        """编译图模型到内存。

        Args:
            graph: 待编译的 Graph 对象
            build_options: 编译选项

        Returns:
            ModelBuffer 编译结果
        """
        if not self._initialized:
            raise AtcCompileError(0, detail="请先调用 initialize() 初始化编译环境")
        return build_model(graph, build_options)

    def save(self, output_file: str, model: ModelBuffer) -> None:
        """保存编译结果到文件。

        Args:
            output_file: 输出文件名（不含 .om 后缀）
            model: 编译结果
        """
        save_model(output_file, model)

    def finalize(self) -> None:
        """释放编译资源。"""
        build_finalize()
        self._initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._initialized:
            self.finalize()
        return False


def options_to_build_options(opts: AtcOptions) -> Dict[str, str]:
    """将 AtcOptions 转换为 API 模式的 build_options 字典。

    Args:
        opts: ATC 编译选项

    Returns:
        适合传给 build_initialize / build_model 的选项字典
    """
    options = {}

    # SoC 版本（必填）
    options["ge.socVersion"] = opts.soc_version

    # 精度模式
    if opts.precision_mode is not None:
        options["ge.exec.precision_mode"] = opts.precision_mode.value
    if opts.precision_mode_v2 is not None:
        options["ge.exec.precision_mode_v2"] = opts.precision_mode_v2.value

    # 性能优化
    options["ge.bufferOptimize"] = opts.buffer_optimize.value
    options["ge.coreType"] = opts.core_type.value

    # ... 其他参数映射

    return options


def build_and_save(graph: Graph, soc_version: str, output_file: str,
                   build_options: Optional[Dict[str, str]] = None,
                   global_options: Optional[Dict[str, str]] = None) -> str:
    """一步到位：初始化 → 编译 → 保存 → 清理。

    Args:
        graph: 待编译的 Graph 对象
        soc_version: SoC 版本
        output_file: 输出文件名（不含 .om 后缀）
        build_options: 编译选项
        global_options: 全局初始化选项

    Returns:
        输出文件路径（含 .om 后缀）
    """
    actual_global = global_options or {}
    actual_global.setdefault("ge.socVersion", soc_version)

    actual_build = build_options or {}

    with ApiAtcCompiler() as compiler:
        compiler.initialize(actual_global)
        model = compiler.build(graph, actual_build)
        compiler.save(output_file, model)

    return output_file + ".om"
```

### 3.7 模型转换器（converter.py）

```python
import os
from typing import Optional

from .compiler import PyAtcCompiler, CompileResult
from .enums import RunMode
from .atc_options import AtcOptions


def convert_model_to_json(om_file: str, json_file: str,
                          timeout: Optional[int] = None) -> CompileResult:
    """将 OM 模型转换为 JSON 文件。

    Args:
        om_file: 输入 OM 文件路径
        json_file: 输出 JSON 文件路径
        timeout: 超时时间（秒）

    Returns:
        CompileResult 转换结果
    """
    compiler = PyAtcCompiler()
    return compiler.convert_to_json(om_file, json_file, timeout=timeout)


def display_model_info(om_file: str,
                       timeout: Optional[int] = None) -> CompileResult:
    """显示 OM 模型详细信息。

    Args:
        om_file: OM 文件路径
        timeout: 超时时间（秒）

    Returns:
        CompileResult 结果，stdout 中包含模型信息
    """
    compiler = PyAtcCompiler()
    return compiler.display_info(om_file, timeout=timeout)


def convert_pbtxt_to_json(pbtxt_file: str, json_file: str,
                          timeout: Optional[int] = None) -> CompileResult:
    """将 pbtxt 文件转换为 JSON。

    Args:
        pbtxt_file: 输入 pbtxt 文件路径
        json_file: 输出 JSON 文件路径
        timeout: 超时时间（秒）

    Returns:
        CompileResult 转换结果
    """
    opts = AtcOptions(
        soc_version="",
        output=json_file,
        mode=RunMode.PBTXT_TO_JSON,
    )
    args = ["--mode", "5", "--om", pbtxt_file, "--json", json_file]
    # ... subprocess 调用
```

### 3.8 模块公共导出（__init__.py）

```python
"""pyatc - Python API for ATC (Ascend Tensor Compiler).

提供两种模式调用 ATC 功能：
1. CLI 封装模式：通过 subprocess 调用 atc.bin
2. API 模式：直接调用 C++ 编译接口

快速开始::

    # 高层 API - 最简使用
    from ge.pyatc import compile_model
    result = compile_model(model="./model.onnx", soc_version="Ascend910B1", output="./output")

    # CLI 编译器
    from ge.pyatc import PyAtcCompiler, AtcOptions
    opts = AtcOptions(model="./model.onnx", framework=FrameworkType.ONNX, ...)
    compiler = PyAtcCompiler()
    result = compiler.compile(opts)

    # API 编译器
    from ge.pyatc import build_and_save
    build_and_save(graph, soc_version="Ascend910B1", output_file="output_model")
"""

# 枚举类型
from .enums import (
    FrameworkType,
    RunMode,
    PrecisionMode,
    PrecisionModeV2,
    OpSelectImplMode,
    BufferOptimize,
    CoreType,
    LogLevel,
    OpDebugLevel,
    CompilerCacheMode,
    ShapeBuildMode,
    ExternalWeight,
    DeterministicLevel,
    AtomicCleanPolicy,
)

# 参数配置
from .atc_options import AtcOptions

# 异常
from .errors import (
    AtcError,
    AtcParamError,
    AtcCompileError,
    AtcRuntimeError,
    AtcTimeoutError,
)

# CLI 编译器
from .compiler import PyAtcCompiler, CompileResult

# API 编译器
from .api_compiler import ApiAtcCompiler, build_and_save

# 模型转换
from .converter import convert_model_to_json, display_model_info, convert_pbtxt_to_json

# 高层便捷函数
from .compiler import PyAtcCompiler
from .enums import RunMode


def compile_model(model: str, soc_version: str, output: str,
                  framework: FrameworkType = FrameworkType.ONNX,
                  **kwargs) -> CompileResult:
    """高层便捷函数：一行代码编译模型。

    自动创建 AtcOptions 并调用 CLI 编译器。

    Args:
        model: 模型文件路径
        soc_version: SoC 版本
        output: 输出文件路径（不含后缀）
        framework: 前端框架类型
        **kwargs: 其他 AtcOptions 字段

    Returns:
        CompileResult 编译结果
    """
    opts = AtcOptions(
        model=model,
        soc_version=soc_version,
        output=output,
        framework=framework,
        **kwargs,
    )
    compiler = PyAtcCompiler()
    return compiler.compile(opts)


__all__ = [
    # 枚举
    "FrameworkType", "RunMode", "PrecisionMode", "PrecisionModeV2",
    "OpSelectImplMode", "BufferOptimize", "CoreType", "LogLevel",
    "OpDebugLevel", "CompilerCacheMode", "ShapeBuildMode",
    "ExternalWeight", "DeterministicLevel", "AtomicCleanPolicy",
    # 配置
    "AtcOptions",
    # 异常
    "AtcError", "AtcParamError", "AtcCompileError", "AtcRuntimeError", "AtcTimeoutError",
    # CLI 编译器
    "PyAtcCompiler", "CompileResult",
    # API 编译器
    "ApiAtcCompiler", "build_and_save",
    # 转换
    "convert_model_to_json", "display_model_info", "convert_pbtxt_to_json",
    # 便捷函数
    "compile_model",
]
```

---

## 4. 数据流设计

### 4.1 CLI 模式数据流

```
用户代码
  │
  ▼
compile_model(model, soc_version, output, ...) 或
PyAtcCompiler().compile(AtcOptions(...))
  │
  ▼
validators.validate_options(opts)  ─── 参数校验
  │
  ▼
compiler._build_cli_args(opts)     ─── AtcOptions → ["--model", "xxx", ...]
  │
  ▼
subprocess.run([atc.bin] + args)   ─── 执行编译
  │
  ▼
CompileResult(success, output_file, stdout, stderr)
```

### 4.2 API 模式数据流

```
用户代码
  │
  ▼
build_and_save(graph, soc_version, output_file, build_options)
  │                     或
ApiAtcCompiler().initialize() / .build(graph) / .save() / .finalize()
  │
  ▼
ge.offline_compile.build_initialize(global_options)  ─── aclgrphBuildInitialize
  │
  ▼
ge.offline_compile.build_model(graph, build_options) ─── aclgrphBuildModel
  │
  ▼
ge.offline_compile.save_model(output_file, model)    ─── aclgrphSaveModel
  │
  ▼
ge.offline_compile.build_finalize()                   ─── aclgrphBuildFinalize
```

---

## 5. 构建集成

### 5.1 打包集成

pyatc 模块是纯 Python 代码（不含 C 扩展），位于 `api/python/ge/ge/pyatc/` 目录下。由于 `setup.py` 使用 `find_packages()` 自动发现包，pyatc 会被自动包含在 `ge-py` wheel 中，无需修改 `setup.py`。

### 5.2 C Wrapper 扩展（可选 - 阶段三）

如果后续需要新增 C wrapper（如 `ParseGraph` 的 Python 绑定），需要：

1. 新增 `api/python/ge/ge_api_c_wrapper/c_atc.cc`
2. 更新 `api/python/ge/ge_api_c_wrapper/CMakeLists.txt` 中的源文件列表
3. 新增 `api/python/ge/ge/pyatc/_capi/pyatc_wrapper.py` ctypes 声明

---

## 6. 测试策略

### 6.1 单元测试（不依赖 CANN 环境）

| 测试文件 | 覆盖内容 |
|---------|---------|
| `test_enums.py` | 枚举值与 ATC 参数的对应关系 |
| `test_options.py` | AtcOptions 构造、默认值、序列化 |
| `test_validators.py` | 参数校验逻辑（必填、互斥、范围） |
| `test_compiler.py` | CLI 参数构建逻辑、mock subprocess |
| `test_api_compiler.py` | options 映射逻辑、mock offline_compile |
| `test_converter.py` | 转换参数构建逻辑 |

### 6.2 集成测试（需 CANN 环境）

| 测试文件 | 覆盖内容 |
|---------|---------|
| `test_cli_compile.py` | 端到端 CLI 编译（ONNX → .om） |
| `test_api_compile.py` | 端到端 API 编译（Graph → .om） |
| `test_convert.py` | OM → JSON 转换 |
| `test_error_cases.py` | 错误场景覆盖 |

---

## 7. 使用示例

### 7.1 最简使用 - 高层 API

```python
from ge.pyatc import compile_model, FrameworkType

result = compile_model(
    model="./resnet50.onnx",
    soc_version="Ascend910B1",
    output="./resnet50_ascend",
    framework=FrameworkType.ONNX,
)
print(f"编译完成: {result.output_file}")
```

### 7.2 完整参数配置

```python
from ge.pyatc import PyAtcCompiler, AtcOptions, FrameworkType, PrecisionMode

opts = AtcOptions(
    soc_version="Ascend910B1",
    model="./yolov5.onnx",
    framework=FrameworkType.ONNX,
    output="./yolov5_ascend",
    input_shape="images:1,3,640,640",
    input_format="NCHW",
    precision_mode=PrecisionMode.FORCE_FP16,
    dynamic_batch_size="1,4,8",
    op_debug_level=0,
    log="info",
)

compiler = PyAtcCompiler()
result = compiler.compile(opts)
if result:
    print(f"成功: {result.output_file}")
```

### 7.3 API 模式 - 从 Graph 编译

```python
from ge.graph import Graph
from ge.pyatc import ApiAtcCompiler, build_and_save

# 方式一：便捷函数
build_and_save(
    graph=my_graph,
    soc_version="Ascend910B1",
    output_file="my_model",
    build_options={"ge.exec.precision_mode": "force_fp16"},
)

# 方式二：上下文管理器
with ApiAtcCompiler() as compiler:
    compiler.initialize({"ge.socVersion": "Ascend910B1"})
    model = compiler.build(my_graph, {"ge.exec.precision_mode": "force_fp16"})
    compiler.save("my_model", model)
```

### 7.4 模型转换

```python
from ge.pyatc import convert_model_to_json, display_model_info

# OM → JSON
result = convert_model_to_json("model.om", "model.json")

# 查看模型信息
result = display_model_info("model.om")
print(result.stdout)
```

### 7.5 预检查

```python
from ge.pyatc import PyAtcCompiler, AtcOptions

opts = AtcOptions(
    soc_version="Ascend910B1",
    model="./model.onnx",
    framework=FrameworkType.ONNX,
    output="./check_output",
)

compiler = PyAtcCompiler()
result = compiler.pre_check(opts)
# 检查报告生成在 check_result.json
```

---

## 8. 错误处理策略

| 错误类型 | 触发场景 | 处理方式 |
|---------|---------|---------|
| `AtcParamError` | 参数校验失败 | 在调用前校验，提供具体参数名和原因 |
| `AtcRuntimeError` | atc.bin 未找到或执行异常 | 提供安装指引和环境变量说明 |
| `AtcCompileError` | 编译失败 | 解析 stderr 提取关键错误信息，包含返回码 |
| `AtcTimeoutError` | 编译超时 | 由用户通过 timeout 参数控制 |

错误消息使用中文，包含具体参数名和建议操作。
