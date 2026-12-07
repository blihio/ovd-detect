# 一键建仓库并推送（在你本机运行，需要 GitHub 账号）
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\setup_repo.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_repo.ps1 -Assignees "A=alice,B=bob,C=carol,D=dave"
#
# 做四件事：
#   1. 检查 git / gh 环境
#   2. 创建私有仓库 ovd-detect 并推送 main
#   3. 创建 14 个标签 + 13 个 issue
#   4. 打印邀请协作者的网址

param(
    [string]$RepoName = "ovd-detect",
    [ValidateSet("private", "public")]
    [string]$Visibility = "private",
    [string]$Assignees = "",
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
function Info($m) { Write-Host $m -ForegroundColor Cyan }
function Ok($m)   { Write-Host "  [OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  [!] $m" -ForegroundColor Yellow }
function Fail($m) { Write-Host "  [X] $m" -ForegroundColor Red }

Set-Location $RepoRoot

Info "== 1/4 检查环境 =="
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Fail "未找到 git，请先安装：https://git-scm.com/download/win"
    exit 1
}
Ok ("git " + (git --version))

$gh = Get-Command gh -ErrorAction SilentlyContinue
if (-not $gh) {
    Warn "未检测到 GitHub CLI (gh)。"
    Write-Host ""
    Write-Host "  方案 A（推荐）：先装 gh，再重跑本脚本" -ForegroundColor White
    Write-Host "      winget install --id GitHub.cli" -ForegroundColor Gray
    Write-Host "      然后【关掉并重开】PowerShell，再执行本脚本" -ForegroundColor Gray
    Write-Host ""
    Write-Host "  方案 B：手动建仓库后推送" -ForegroundColor White
    Write-Host "      1) 打开 https://github.com/new ，名字填 $RepoName，选 Private，不要勾 README" -ForegroundColor Gray
    Write-Host "      2) 执行下面三行：" -ForegroundColor Gray
    Write-Host "         git remote add origin https://github.com/<你的用户名>/$RepoName.git" -ForegroundColor DarkGray
    Write-Host "         git branch -M main" -ForegroundColor DarkGray
    Write-Host "         git push -u origin main" -ForegroundColor DarkGray
    Write-Host ""
    exit 2
}
Ok ("gh " + (gh --version | Select-Object -First 1))

# 登录状态
gh auth status 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Warn "gh 未登录，即将进入登录流程..."
    gh auth login -h github.com -p https -w
}
Ok "gh 已登录"

Info "== 2/4 创建仓库并推送 =="
if (-not (Test-Path ".git")) {
    git init | Out-Null
    Ok "已初始化本地仓库"
}
git add -A
$pending = git status --porcelain
if ($pending) {
    git -c user.name="course-bot" -c user.email="course-bot@local" commit -q -m "chore: 更新任务与文档"
    Ok "已提交本地改动"
}

$hasOrigin = (git remote 2>$null) -contains "origin"
if ($hasOrigin) {
    Warn "已存在 origin，跳过创建，直接推送"
    git branch -M main
    git push -u origin main
} else {
    gh repo create $RepoName --$Visibility --source=. --remote=origin --push
    if ($LASTEXITCODE -ne 0) { Fail "创建仓库失败，请检查是否已存在同名仓库"; exit 1 }
}
Ok "代码已推送"

$repoUrl = gh repo view --json url -q .url
Ok "仓库地址：$repoUrl"

Info "== 3/4 创建标签与 issue =="
$py = Get-Command python -ErrorAction SilentlyContinue
if ($py) {
    if ($Assignees) {
        python tools\create_issues.py --map $Assignees
    } else {
        Warn "未提供 -Assignees，issue 将不指派给具体人（可在网页上补）"
        python tools\create_issues.py
    }
} else {
    Warn "未找到 python，请手动按 .github/ISSUES_ALL.md 创建 issue"
}

Info "== 4/4 邀请协作者 =="
$owner = gh repo view --json owner -q .owner.login
Write-Host ""
Write-Host "  打开下面这个网址，把另外三个人加进来：" -ForegroundColor White
Write-Host "  $repoUrl/settings/access" -ForegroundColor Green
Write-Host ""
Write-Host "  他们接受邀请后，这样开始：" -ForegroundColor White
Write-Host "    git clone $repoUrl.git" -ForegroundColor Gray
Write-Host "    cd $RepoName" -ForegroundColor Gray
Write-Host "    pip install -r requirements.txt" -ForegroundColor Gray
Write-Host "    `$env:HF_ENDPOINT='https://hf-mirror.com'" -ForegroundColor Gray
Write-Host "    python tests\smoke.py" -ForegroundColor Gray
Write-Host ""
Ok "完成"