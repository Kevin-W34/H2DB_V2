#!/bin/bash

# ==============================================================================
# 脚本名称: generate_tree_with_cloc.sh
# 脚本功能: 导出项目结构树并统计代码行数，同时排除与源码无关的文件和目录。
# 使用方法:
#   1. 将此脚本放置在你的项目根目录。
#   2. 给予执行权限: chmod +x generate_tree_with_cloc.sh
#   3. 运行脚本: ./generate_tree_with_cloc.sh
# ==============================================================================

# --- 配置区 ---

# 1. 定义要排除的目录和文件模式 (用于 tree 命令)
#    使用 "|" 分隔多个模式。
EXCLUDE_PATTERNS=".git|node_modules|build|cmake-build-release|cmake-build-debug|dist|target|.vscode|.idea|__pycache__|*.log|venv|.venv|env|vendor|results"

# 2. 定义要排除的纯目录名 (用于 cloc 命令)
#    从上面的模式中提取出纯目录名，用逗号分隔。
EXCLUDE_DIRS=".git,node_modules,build,cmake-build-release,cmake-build-debug,dist,target,.vscode,.idea,__pycache__,venv,.venv,env,vendor,results"

# 3. 定义要排除的文件模式 (用于 cloc 命令)
#    从上面的模式中提取出文件通配符，用'|'分隔，这是Perl正则表达式。
EXCLUDE_FILES="\.log$" # 匹配以 .log 结尾的文件

# 4. 定义输出文件名
OUTPUT_FILE="project_structure_and_stats.md"


# --- 执行区 ---

# 检查 tree 命令是否存在
if ! command -v tree &> /dev/null
then
    echo "❌ 错误: 'tree' 命令未找到。"
    echo "请先安装它。在Ubuntu/Debian上，请运行: sudo apt-get update && sudo apt-get install tree"
    exit 1
fi

# 检查 cloc 命令是否存在
if ! command -v cloc &> /dev/null
then
    echo "❌ 错误: 'cloc' 命令未找到。"
    echo "请先安装它。在Ubuntu/Debian上，请运行: sudo apt-get update && sudo apt-get install cloc"
    exit 1
fi

echo "🚀 开始生成项目报告..."
echo "📂 项目路径: $(pwd)"
echo "📝 输出文件: ${OUTPUT_FILE}"

# --- 1. 生成项目结构树 ---
echo "🌳 正在生成文件结构树..."
echo "🚫 [tree] 将排除模式: ${EXCLUDE_PATTERNS}"

# 生成文件头信息和Tree部分
{
  echo "# Project Structure and Code Statistics"
  echo ""
  echo "## 📁 Project Directory Tree"
  echo ""
  echo "\`\`\`"
  echo "Project: $(basename "$(pwd)")"
  echo "Generated at: $(date)"
  echo "========================================="
  echo ""
} > "${OUTPUT_FILE}"

# 执行tree命令
tree -aF --dirsfirst -I "${EXCLUDE_PATTERNS}" >> "${OUTPUT_FILE}"

# 补全Tree代码块
echo "\`\`\`" >> "${OUTPUT_FILE}"
echo "✅ 文件结构树生成完毕。"
echo ""

# --- 2. 统计代码行数 ---
echo "📊 正在统计代码行数..."
echo "🚫 [cloc] 将排除目录: ${EXCLUDE_DIRS}"
echo "🚫 [cloc] 将排除文件: ${EXCLUDE_FILES}"

# 准备cloc命令的参数
CLOC_CMD="cloc . --exclude-dir=${EXCLUDE_DIRS}"
if [ -n "$EXCLUDE_FILES" ]; then
    CLOC_CMD="${CLOC_CMD} --not-match-f='${EXCLUDE_FILES}'"
fi

# 生成cloc部分标题
{
  echo ""
  echo "## 📊 Code Statistics (Lines of Code)"
  echo ""
  echo "使用 \`cloc\` 工具统计，已排除构建产物、依赖、日志和配置等文件。"
  echo ""
  echo "\`\`\`text" # 使用text确保格式不会乱
} >> "${OUTPUT_FILE}"

# 执行cloc命令，并将结果追加到输出文件
# 使用 eval 是为了正确处理包含引号和特殊字符的命令字符串
eval "${CLOC_CMD}" >> "${OUTPUT_FILE}"

# 补全cloc代码块
echo "\`\`\`" >> "${OUTPUT_FILE}"

echo "✅ 代码统计完成。"
echo "🎉 成功！项目报告已完整导出到 ${OUTPUT_FILE}"

