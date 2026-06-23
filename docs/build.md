# Build from Source

> For the Chinese version, see [源码构建](zh/build.md).

This document provides instructions for building GE (Graph Engine) from source. For detailed steps, please refer to the [Chinese build guide](zh/build.md) which covers:

1. **Environment Preparation** - Installing CANN toolkit and ops packages
2. **Environment Verification** - Verifying the installation
3. **Environment Variable Configuration** - Setting up required env vars
4. **Source Code Compilation** - Building GE packages
5. **Local Validation (UT/ST)** - Running unit and system tests
6. **Installation and Uninstallation** - Installing built packages

## Quick Start

```bash
# Clone the repository
git clone https://gitcode.com/cann/ge.git
cd ge

# Install dependencies
pip3 install -r requirements.txt

# Build all packages
bash build.sh

# Or build specific packages
bash build.sh --ge_compiler
bash build.sh --ge_executor
bash build.sh --dflow
```

For complete instructions, see [源码构建](zh/build.md).
