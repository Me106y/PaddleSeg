#!/bin/bash
# vA 发布流程：本地编译验证 → 打包 → 同步 Overleaf → 校验 md5
# 任一环节失败即中止，不会把有问题的版本推到云端。
# 用法：./publish_vA.sh

set -uo pipefail
ROOT=/Users/Zhuanz/Desktop/PaddleSeg
cd "$ROOT" || exit 1

echo "==== 1/4 本地编译验证 ===="
if ! ./scripts/verify_build.sh "$ROOT/IMWUT_vA_system"; then
    echo
    echo "✗ 编译未通过，已中止同步。请修好后再跑。"
    exit 1
fi

echo
echo "==== 2/4 打包 ===="
rm -f IMWUT_vA_system.zip
zip -q -r IMWUT_vA_system.zip IMWUT_vA_system -x "*.DS_Store"
ls -lh IMWUT_vA_system.zip | awk '{print "  已生成 "$9" ("$5")"}'

echo
echo "==== 3/4 同步 Overleaf ===="
if ! python3 scripts/sync_vA.py; then
    echo "✗ 同步脚本执行失败"
    exit 1
fi

echo
echo "==== 4/4 校验云端内容 ===="
if ! python3 scripts/verify_vA.py; then
    echo "✗ 云端校验失败"
    exit 1
fi

echo
echo "✓ 全部完成：编译通过 + 已同步 + md5 一致"
