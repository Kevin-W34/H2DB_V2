#!/bin/bash

# 遇到错误立即停止
set -e

echo "=== 开始安装 H2DB_V2 依赖 ==="

# 1. 更新 apt 软件源
echo "[1/4] 更新软件源..."
sudo apt-get update

# 2. 安装基础编译工具 (GCC/G++, make 等)
echo "[2/4] 安装基础编译工具..."
sudo apt-get install -y build-essential git wget

# 3. 安装 Intel TBB 库 (CMakeLists.txt 中 find_package(TBB REQUIRED) 需要)
echo "[3/4] 安装 Intel TBB 开发库..."
sudo apt-get install -y libtbb-dev

# 4. 安装/更新 CMake (要求 >= 3.22)
echo "[4/4] 检查并安装 CMake (版本需 >= 3.22)..."

# 获取当前 CMake 版本（如果存在）
CURRENT_CMAKE_VER=$(cmake --version 2>/dev/null | head -n1 | awk '{print $3}')
REQUIRED_VER="3.22"

# 版本比较函数
version_ge() {
    [ "$1" = "$(echo -e "$1\n$2" | sort -V | tail -n1)" ]
}

if [ -n "$CURRENT_CMAKE_VER" ] && version_ge "$CURRENT_CMAKE_VER" "$REQUIRED_VER"; then
    echo "检测到 CMake $CURRENT_CMAKE_VER，满足版本要求。"
else
    echo "当前 CMake 版本 ($CURRENT_CMAKE_VER) 过低或未安装。正在通过 pip 安装最新版 CMake..."

    # 尝试通过 pip 安装最新版 CMake（这是在云服务器上获取新版最快的方法）
    if command -v pip3 &> /dev/null; then
        sudo pip3 install cmake --upgrade
    elif command -v pip &> /dev/null; then
        sudo pip install cmake --upgrade
    else
        # 如果没有 pip，先安装 python3-pip
        sudo apt-get install -y python3-pip
        sudo pip3 install cmake --upgrade
    fi

    # 将 pip 安装的 cmake 软链接到 /usr/bin (如果不在 PATH 中)
    local_cmake_path=$(which cmake)
    if [ -z "$local_cmake_path" ]; then
        # 通常 pip 安装到 /usr/local/bin 或 ~/.local/bin，确保其可见
        export PATH=$PATH:$HOME/.local/bin:/usr/local/bin
    fi
fi

echo "=== 依赖安装完成！ ==="