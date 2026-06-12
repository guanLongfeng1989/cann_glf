#!/bin/bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
acl_root=$(cd "${script_dir}/.." && pwd)

samples=(
  "4_sample_aclblas_gemm"
  "5_sample_aclop_gemm"
  "6_sample_aclnn_gemm"
)

for sample in "${samples[@]}"; do
  sample_dir="${acl_root}/${sample}"
  bash "${sample_dir}/scripts/build.sh"
  bash "${sample_dir}/scripts/run.sh"
done

python3 - "${acl_root}" <<'PY'
import pathlib
import struct
import sys

acl_root = pathlib.Path(sys.argv[1])
expected_size = 64 * 64 * 2
result_files = {
    "ACLBLAS": acl_root / "4_sample_aclblas_gemm" / "output" / "result.bin",
    "ACLOP": acl_root / "5_sample_aclop_gemm" / "output" / "result.bin",
    "ACLNN": acl_root / "6_sample_aclnn_gemm" / "output" / "result.bin",
}


def read_result(name, path):
    data = path.read_bytes()
    if len(data) != expected_size:
        print(f"{name} result size mismatch: expected {expected_size}, got {len(data)}", file=sys.stderr)
        sys.exit(1)
    return struct.unpack(f"<{expected_size // 2}H", data)


results = {name: read_result(name, path) for name, path in result_files.items()}

for left_name, right_name in (("ACLBLAS", "ACLNN"), ("ACLOP", "ACLNN"), ("ACLBLAS", "ACLOP")):
    left = results[left_name]
    right = results[right_name]
    for index, (left_value, right_value) in enumerate(zip(left, right)):
        if left_value != right_value:
            print(
                f"{left_name} vs {right_name} mismatch at index {index}: "
                f"{left_name}={left_value}, {right_name}={right_value}",
                file=sys.stderr,
            )
            sys.exit(1)
    print(f"{left_name} vs {right_name}: max_error=0")

print("SAMPLE PASSED")
PY
