#!/bin/bash

# 遇到错误立即停止
set -e

echo "=== 开始安装 H2DB_V2 依赖 ==="

# 1. 更新 apt 软件源
echo "[1/4] 更新软件源..."
apt-get update

# 2. 安装基础编译工具 (GCC/G++, make 等)
echo "[2/4] 安装基础编译工具..."
apt-get install -y build-essential git wget

# 3. 安装 Intel TBB 库
echo "[3/4] 安装 Intel TBB 开发库..."
apt-get install -y libtbb-dev

# 4. 安装/更新 CMake (要求 >= 3.22)
echo "[4/4] 检查并安装 CMake (版本需 >= 3.22)..."

CURRENT_CMAKE_VER=$(cmake --version 2>/dev/null | head -n1 | awk '{print $3}')
REQUIRED_VER="3.22"

version_ge() {
    [ "$1" = "$(echo -e "$1\n$2" | sort -V | tail -n1)" ]
}

if [ -n "$CURRENT_CMAKE_VER" ] && version_ge "$CURRENT_CMAKE_VER" "$REQUIRED_VER"; then
    echo "检测到 CMake $CURRENT_CMAKE_VER，满足版本要求。"
else
    echo "当前 CMake 版本 ($CURRENT_CMAKE_VER) 过低或未安装。正在通过 pip 安装最新版 CMake..."

    if command -v pip3 &> /dev/null; then
        pip3 install cmake --upgrade
    elif command -v pip &> /dev/null; then
        pip install cmake --upgrade
    else
        apt-get install -y python3-pip
        pip3 install cmake --upgrade
    fi

    # 确保 pip 安装的 cmake 在 PATH 中
    export PATH=$PATH:$HOME/.local/bin:/usr/local/bin
fi

# 5. 配置 CUDA 环境 (解决 nvcc not found)
echo "[5/5] 检查并配置 CUDA 环境..."

if command -v nvcc &> /dev/null; then
    echo "nvcc 已在 PATH 中，无需配置。"
else
    echo "当前 PATH 中未找到 nvcc，正在搜索默认路径..."

    # 常见的 CUDA 安装路径
    CUDA_PATH=""
    if [ -d "/usr/local/cuda/bin" ]; then
        CUDA_PATH="/usr/local/cuda"
    elif [ -d "/usr/local/cuda-12/bin" ]; then
        CUDA_PATH="/usr/local/cuda-12"
    fi

    if [ -n "$CUDA_PATH" ]; then
        echo "发现 CUDA 安装在: $CUDA_PATH"

        # 临时导出变量供本次脚本后续使用 (如果有后续编译命令)
        export PATH=$PATH:$CUDA_PATH/bin
        export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CUDA_PATH/lib64

        # 永久写入环境变量 (针对 bash)
        # 判断是否已经写入过，防止重复添加
        if ! grep -q "$CUDA_PATH/bin" ~/.bashrc; then
            echo "正在将 CUDA 路径写入 ~/.bashrc 以便永久生效..."
            echo >> ~/.bashrc
            echo "# Added by install_deps.sh" >> ~/.bashrc
            echo "export PATH=\$PATH:$CUDA_PATH/bin" >> ~/.bashrc
            echo "export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:$CUDA_PATH/lib64" >> ~/.bashrc
            echo "环境变量已写入。请在当前终端运行 'source ~/.bashrc' 或重新登录以生效。"
        fi
    else
        echo "警告：未在默认路径 (/usr/local/cuda*) 找到 CUDA。"
        echo "如果确定已安装，请尝试安装 nvidia-cuda-toolkit: apt-get install -y nvidia-cuda-toolkit"
    fi
fi

echo "=== 依赖安装完成！ ==="
echo "注意：如果刚才添加了 CUDA 路径，请执行 'source ~/.bashrc' 刷新环境。"