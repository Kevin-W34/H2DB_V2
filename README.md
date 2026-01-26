---

# H2DB

**H2DB** 是一个支持异构计算（CPU + GPU）的高性能数据库原型系统，专注于研究不同的并发控制（Concurrency Control, CC）协议在混合负载下的表现

## 📋 功能特性

* **异构执行支持**：支持仅 CPU 执行以及 CPU-GPU 协同执行模式。
* **多种并发控制协议**：
* Silo
* TicToc
* NoWait
* **GPU 专用/优化协议**：EPIC, GACCO, LTPG, SUBStream(HOTS)。


* **基准测试（Benchmarks）**：
* **TPC-C**：模拟复杂的在线事务处理（OLTP）负载。
* **YCSB**：模拟云服务的大规模基础读写负载。


* **自动化测试脚本**：提供一键安装依赖、编译和自动化运行大规模实验的脚本。

## 🛠️ 环境依赖

在运行本项目之前，请确保您的系统满足以下要求：

* **操作系统**: Linux (推荐 Ubuntu/Debian)
* **编译器**: GCC/G++ (支持 C++17)
* **构建工具**: CMake >= 3.22
* **依赖库**: Intel TBB (Threading Building Blocks)
* **GPU 环境**: NVIDIA GPU 及 CUDA Toolkit (nvcc)

## 🚀 快速开始

### 1. 环境准备

项目提供了一个自动化的依赖安装脚本，适用于 Ubuntu/Debian 系统。

```bash
chmod +x install_deps.sh
sudo ./install_deps.sh

```

该脚本会自动：

* 更新软件源并安装基础编译工具。
* 安装 `libtbb-dev`。
* 检查并升级 `CMake` 到 3.22+ 版本。
* 检查并配置 `CUDA` 环境变量。

### 2. 编译项目

使用提供的 `cc.sh` 脚本进行 Release 模式编译。

**注意**：`cc.sh` 默认进入 `cmake-build-release` 目录。首次编译前，建议手动创建该目录或使用以下标准 CMake 流程：

**推荐编译方式**：

```bash
mkdir -p cmake-build-release
cd cmake-build-release
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
cd ..

```

或者尝试直接运行脚本（需确保目录存在）：

```bash
chmod +x cc.sh
./cc.sh

```

### 3. 运行基准测试

#### 方式 A：使用自动化测试脚本 (推荐)

`run_benchmark.sh` 是一个功能强大的自动化测试套件，支持批量运行 TPC-C 和 YCSB 测试，并自动保存结果。

```bash
chmod +x run_benchmark.sh

# 运行所有基准测试 (TPC-C 和 YCSB)
./run_benchmark.sh

# 仅运行 TPC-C
./run_benchmark.sh --tpcc

# 仅运行 YCSB
./run_benchmark.sh --ycsb

# 空跑模式 (仅打印命令，不实际执行)
./run_benchmark.sh --dry-run

```

**测试结果**将保存在 `results/YYYYMMDD_HHMMSS/` 目录下。

#### 方式 B：手动运行

您可以直接调用编译生成的可执行文件 `H2DB` 进行自定义测试：

```bash
./cmake-build-release/H2DB --benchmark <0|1> --cc <CC_ID> --use-gpu <0|1> [其他参数]

```

**参数说明**（参考 `run_benchmark.sh`）：

* `--benchmark`: `0` 为 TPC-C, `1` 为 YCSB。
* `--cc`: 并发控制协议 ID。
* `--use-gpu`: `0` 仅 CPU, `1` 使用 GPU。
* `--threads`: CPU 线程数。
* `--scale-factor`: 数据规模因子。
* `--batch-size`: GPU 批处理大小。
* `--duration`: 测试持续时间（秒）。
