# 一键环境搭建（issue #1）
#
# 用法（在仓库根目录，Windows PowerShell 5.1+ / pwsh 7+）：
#   pwsh -File scripts\setup_env.ps1
#   pwsh -File scripts\setup_env.ps1 -Python "C:\Users\me\AppData\Local\Programs\Python\Python312\python.exe"
#
# 做的事：
#   1. 建 .venv（Python 3.10~3.12）
#   2. 装 CUDA 版 torch + torchvision（aliyun 镜像）
#   3. 装 requirements.txt + ultralytics（可选）
#   4. 权重下到 data/hf-cache
#   5. 跑 tests/smoke.py 自检
param(
    [string]$Python = "python",
    [switch]$SkipModels,
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

Write-Host "== 1/5 创建虚拟环境 ==" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $Python -m venv .venv
}
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py -c "import sys; print('Python', sys.version.split()[0], sys.executable)"

Write-Host "== 2/5 安装 torch ==" -ForegroundColor Cyan
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
if ($CpuOnly) {
    & $py -m pip install torch torchvision `
        -i https://pypi.tuna.tsinghua.edu.cn/simple
} else {
    & $py -m pip install torch torchvision `
        --index-url https://mirrors.aliyun.com/pytorch-wheels/cu124 `
        --trusted-host mirrors.aliyun.com
}
& $py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

Write-Host "== 3/5 安装其余依赖 ==" -ForegroundColor Cyan
& $py -m pip install -r requirements.txt `
    -i https://pypi.tuna.tsinghua.edu.cn/simple
& $py -m pip install ultralytics segment-anything `
    -i https://pypi.tuna.tsinghua.edu.cn/simple

if (-not $SkipModels) {
    Write-Host "== 4/5 下载权重（约 3.6GB，可中断续传） ==" -ForegroundColor Cyan
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    $env:HF_HOME = Join-Path $root "data\hf-cache"
    & $py tools\download_models.py --models gdino,owlv2,clip,blip,sam
}

Write-Host "== 5/5 纯逻辑自检 ==" -ForegroundColor Cyan
& $py tests\smoke.py

Write-Host "`n环境就绪。下一步：" -ForegroundColor Green
Write-Host "  pwsh -File scripts\run_baselines.ps1"
Write-Host "  pwsh -File scripts\run_proposal_study.ps1"