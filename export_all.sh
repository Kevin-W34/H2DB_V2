#!/bin/bash

# ==============================================================================
# C++/CUDA 项目源码导出工具 (Clean Version)
# 特点：严格过滤编译产物，只导出纯净的源代码
# ==============================================================================

# 1. 输出文件名
OUTPUT_FILE="H2DB_V2_source_code.txt"

# 2. 【关键】定义要忽略的目录 (编译目录、Git目录、IDE配置目录)
# 这些目录下的内容会被完全跳过，不会出现在目录树或文件内容中
IGNORE_DIRS=(
    ".git"
    ".idea"
    ".vscode"
    "build"
    "cmake-build-debug"
    "cmake-build-release"
    "bin"
    "lib"
    "obj"
    "out"
    "__pycache__"
)

# 3. 【关键】定义允许导出的源码后缀 (白名单)
# 只有匹配这些后缀的文件才会被读取
ALLOWED_EXTENSIONS="\.cpp$|\.c$|\.cc$|\.cxx$|\.h$|\.hpp$|\.cu$|\.cuh$|\.cmake$|CMakeLists\.txt$|\.sh$|\.py$|\.md$"

# ==============================================================================

# 构建 find 命令的忽略参数 (Prune logic)
# 这会告诉 find 命令：如果遇到这些目录，直接跳过，不要进去找
PRUNE_EXPR=""
for dir in "${IGNORE_DIRS[@]}"; do
    if [ -z "$PRUNE_EXPR" ]; then
        PRUNE_EXPR="-name \"$dir\""
    else
        PRUNE_EXPR="$PRUNE_EXPR -o -name \"$dir\""
    fi
done

echo "正在导出纯净源码..."
echo "忽略目录: ${IGNORE_DIRS[*]}"
echo "输出文件: $OUTPUT_FILE"

# 清空输出文件
> "$OUTPUT_FILE"

{
    echo "================================================================================"
    echo "PROJECT EXPORT (CLEAN SOURCE ONLY)"
    echo "Time: $(date)"
    echo "================================================================================"
    echo ""

    echo "================================================================================"
    echo "1. DIRECTORY STRUCTURE (Excluding build artifacts)"
    echo "================================================================================"
    echo ""

    # 使用 tree 命令 (如果存在)，并应用忽略列表
    if command -v tree &> /dev/null; then
        # 构建 tree 的忽略模式 (例如: .git|build|bin)
        TREE_IGNORE=$(IFS='|'; echo "${IGNORE_DIRS[*]}")
        tree -I "$TREE_IGNORE" --prune
    else
        # 如果没有 tree，使用 find 模拟，同样应用忽略逻辑
        # 这里的逻辑是：如果是忽略目录则 prune，否则打印
        eval "find . \( $PRUNE_EXPR \) -prune -o -print" | sed -e "s/[^-][^\/]*\//  |/g" -e "s/|\([^ ]\)/|-\1/"
    fi

    echo ""
    echo ""
    echo "================================================================================"
    echo "2. SOURCE CODE CONTENT"
    echo "================================================================================"
    echo ""

    # 核心逻辑：
    # 1. 查找当前目录
    # 2. 遇到 IGNORE_DIRS 中的目录，直接剪枝 (-prune)，不再深入
    # 3. 在剩余文件中，只匹配 ALLOWED_EXTENSIONS 白名单

    eval "find . \( $PRUNE_EXPR \) -prune -o -type f -print" | \
    grep -E "$ALLOWED_EXTENSIONS" | \
    sort | \
    while read -r file; do

        # 跳过输出文件自身
        if [[ "$file" == "./$OUTPUT_FILE" ]]; then continue; fi

        echo "--------------------------------------------------------------------------------"
        echo "FILE: $file"
        echo "--------------------------------------------------------------------------------"

        # 读取内容
        cat "$file"

        echo ""
        echo ""
    done

} >> "$OUTPUT_FILE"

echo "导出完成！"
