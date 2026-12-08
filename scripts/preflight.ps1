# 提交前自检（等价于 CI，但跑在本机）
#
#   powershell -ExecutionPolicy Bypass -File scripts\preflight.ps1
#
# 全部通过再 push。PR 前务必跑一次。

$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Step($name, $block) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $block
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [FAIL] 失败" -ForegroundColor Red
        $script:failed++
    } else {
        Write-Host "  [OK] 通过" -ForegroundColor Green
    }
}

$failed = 0

Step "纯逻辑自测（提示词解析 / AP / 融合）" { python tests\smoke.py }
Step "层级词表与属性验证单测" { python tests\test_hierarchy_attr.py }
Step "数据集格式校验" { python tests\validate_dataset.py data\testset\annotations.json }
Step "脚本语法检查" {
    python -c "import py_compile,glob;[py_compile.compile(f,doraise=True) for f in glob.glob('ovd/*.py')+glob.glob('tools/*.py')+['run_eval.py']]"
}

Write-Host ""
if ($failed -gt 0) {
    Write-Host "共 $failed 项失败，先修再提交。" -ForegroundColor Red
    exit 1
}
Write-Host "全部通过，可以提交 🎉" -ForegroundColor Green