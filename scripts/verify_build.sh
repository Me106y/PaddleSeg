#!/bin/bash
# 本地编译验证：用 tectonic 编一遍 vA，检查错误 / 未定义引用 / 未定义引文。
# 用法：./verify_build.sh [源目录]
# 退出码：0 = 通过，1 = 失败（此时不要同步 Overleaf）

set -uo pipefail

SRC="${1:-/Users/Zhuanz/Desktop/PaddleSeg/IMWUT_vA_system}"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

cp -r "$SRC"/* "$BUILD"/ 2>/dev/null
cd "$BUILD" || exit 1

echo "▶ 编译 $SRC ..."
if ! tectonic -X compile main.tex --keep-intermediates --keep-logs >build.out 2>&1; then
    echo "✗ 编译失败"
    grep -nE "^!|Error|error:" build.out | head -20
    tail -20 build.out
    exit 1
fi

FAIL=0

# 1) TeX 错误
if grep -qE "^! " build.out; then
    echo "✗ 存在 TeX 错误："
    grep -nE "^! " build.out | head -10
    FAIL=1
fi

# 2) 未定义引用 / 重复定义 / 未定义引文
if [ -f main.log ]; then
    UNDEF=$(grep -cE "Reference .* undefined|Citation .* undefined|multiply defined" main.log)
    if [ "$UNDEF" -gt 0 ]; then
        echo "✗ 引用问题 $UNDEF 处："
        grep -nE "Reference .* undefined|Citation .* undefined|multiply defined" main.log | head -10
        FAIL=1
    fi
    # 3) 缺图
    if grep -qE "File .* not found" main.log; then
        echo "✗ 缺少文件："
        grep -nE "File .* not found" main.log | head -5
        FAIL=1
    fi
fi

if [ "$FAIL" -eq 0 ]; then
    PAGES=$(pdfinfo main.pdf 2>/dev/null | awk '/Pages/{print $2}')
    SIZE=$(ls -lh main.pdf | awk '{print $5}')
    echo "✓ 编译通过（${PAGES:-?} 页，${SIZE}），无未定义引用"
    exit 0
fi
exit 1
