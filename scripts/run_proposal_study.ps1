# 提议召回率实验（issue #5）
#
# 用法（在仓库根目录）：
#   pwsh -File scripts\run_proposal_study.ps1
#   pwsh -File scripts\run_proposal_study.ps1 -Limit 40 -MaxBoxes 300
#
# 产出：
#   results\proposal\proposal_metrics.json
#   results\proposal\proposal_table.md
param(
    [string]$Data = "data\testset\annotations.json",
    [string]$Device = "cuda",
    [int]$MaxSide = 1024,
    [int]$Limit = 0,
    [int]$MaxBoxes = 300,
    [int]$PointsPerSide = 16,
    [string]$Methods = "detector_prompt,gdino,selective_search,sam,hybrid"
)

$ErrorActionPreference = "Stop"
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HOME = (Join-Path (Get-Location) "data\hf-cache")
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = (Get-Location).Path

$argsList = @(
    "--data", $Data,
    "--device", $Device,
    "--max-boxes", "$MaxBoxes",
    "--points-per-side", "$PointsPerSide",
    "--methods", $Methods,
    "--out", "results\proposal"
)
if ($Limit -gt 0) { $argsList += @("--limit", "$Limit") }

Write-Host "提议召回率评测：$Methods" -ForegroundColor Cyan
python tools\proposal_eval.py @argsList