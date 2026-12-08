# 基线复现与耗时标定（issue #3）
#
# 用法（在仓库根目录）：
#   pwsh -File scripts\run_baselines.ps1
#   pwsh -File scripts\run_baselines.ps1 -MaxSide 800 -Half
#
# 产出：
#   results\closed\result.json
#   results\baseline_gdino\result.json
#   results\baseline_owlv2\result.json
#   results_table.md
param(
    [string]$Data = "data\testset\annotations.json",
    [string]$Device = "cuda",
    [int]$MaxSide = 1024,
    [int]$Limit = 0,
    [switch]$Half,
    [switch]$SkipYolo,
    [switch]$SkipOwlv2
)

$ErrorActionPreference = "Stop"
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HOME = (Join-Path (Get-Location) "data\hf-cache")
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = (Get-Location).Path

$common = @("--data", $Data, "--device", $Device, "--max-side", "$MaxSide")
if ($Half) { $common += "--half" }
if ($Limit -gt 0) { $common += @("--limit", "$Limit") }

Write-Host "`n[1/4] 先跑 3 张测时 ..." -ForegroundColor Cyan
python run_eval.py @common --mode baseline --detector gdino --limit 3 --out results\_timeit

if (-not $SkipYolo) {
    Write-Host "`n[2/4] 闭集反例 YOLOv8 ..." -ForegroundColor Cyan
    python run_eval.py @common --mode closed --detector yolo --out results\closed
}

Write-Host "`n[3/4] 基线 G-DINO ..." -ForegroundColor Cyan
python run_eval.py @common --mode baseline --detector gdino --out results\baseline_gdino

if (-not $SkipOwlv2) {
    Write-Host "`n[4/4] 基线 OWLv2 ..." -ForegroundColor Cyan
    python run_eval.py @common --mode baseline --detector owlv2 --out results\baseline_owlv2
}

Write-Host "`n汇总 ..." -ForegroundColor Cyan
python tools\make_table.py results\closed results\baseline_gdino results\baseline_owlv2