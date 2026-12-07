# 把项目推到 GitHub（5 分钟）

我这边没有网络、也没有你的 GitHub 账号权限，所以仓库需要你最后点一下。
**代码、`.gitignore`、13 个 issue、issue 模板、协作说明都已就绪**，你只需执行下面的命令。

---

## 步骤 1：在网页上建一个空仓库

1. 打开 <https://github.com/new>
2. Repository name 填 `ovd-detect`
3. 选 **Private**（作业项目建议私有，避免和同学撞车）
4. **不要**勾选 "Add a README file"、".gitignore"、"license"（本地已经有了，勾了会冲突）
5. 点 Create repository

建好后页面会显示一串命令，先别管，按下面执行。

---

## 步骤 2：本地提交并推送

在项目目录里打开 PowerShell（`Win + R` 输入下面这行回车）：

```
explorer "C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\ovd-detect"
```

然后在地址栏输入 `powershell` 回车，或直接在终端里 `cd` 进去，执行：

```powershell
cd C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\ovd-detect

git init
git add .
git commit -m "feat: 开放词表目标检测系统初始版本

- 四段式流水线：提示词解析 / 类无关提议 / 多源命名 / 融合拒识
- 四种运行模式与批量评测脚本
- 13 个任务 issue 与协作模板
- 汇报 PPT 与课程报告模板"

git branch -M main
git remote add origin https://github.com/<你的用户名>/ovd-detect.git
git push -u origin main
```

把 `<你的用户名>` 换成实际用户名。首次推送会要求登录，用 **Personal Access Token**
（GitHub 已不支持密码）：Settings → Developer settings → Personal access tokens →
Tokens (classic) → Generate new token，勾 `repo` 权限，复制出来当密码用。

> 如果推送报 TLS 或连接失败，先试：
> `git config --global http.proxy http://127.0.0.1:7890`（端口按你的代理改）

---

## 步骤 3：把另外三个人拉进来

仓库页 → **Settings** → 左侧 **Collaborators** → **Add people** →
输入他们的 GitHub 用户名或邮箱 → 发送邀请。

他们接受后就能 clone、开分支、提 PR。

---

## 步骤 4：创建 13 个 issue

### 方式 A：装 gh CLI 自动建（推荐，1 分钟）

```powershell
winget install --id GitHub.cli
# 关掉并重开一个 PowerShell 窗口，让 PATH 生效
gh auth login          # 选 GitHub.com → HTTPS → 浏览器登录

cd C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\ovd-detect
python tools\create_issues.py --map A=<A的用户名>,B=<B的用户名>,C=<C的用户名>,D=<D的用户名>
```

不填 `--map` 也能建，只是不指派给具体人，后面在网页上手动指派即可。

想先预览会建什么：

```powershell
python tools\create_issues.py --dry-run
```

### 方式 B：不装 gh，手动建

打开 `.github/ISSUES_ALL.md`，里面每个 issue 都写好了**标题、标签、指派对象、正文**，
照着一个一个在网页上新建即可（13 个，约 15 分钟）。

---

## 步骤 5（可选但建议）：保护 main 分支

Settings → Branches → Add branch protection rule → 分支名填 `main` →
勾 "Require a pull request before merging"。

这样四个人不会互相覆盖，所有改动走 PR。课程报告里写「团队合作」时，
提交记录和 PR 记录就是最好的证据。

---

## 建好之后，让每个人这样开始

```powershell
git clone https://github.com/<你的用户名>/ovd-detect.git
cd ovd-detect
pip install -r requirements.txt
$env:HF_ENDPOINT="https://hf-mirror.com"
python tests\smoke.py
```

然后去 Issues 页面认领自己的任务，开分支干活：

```powershell
git checkout -b feat/你的模块
```

---

## 常见问题

| 问题 | 处理 |
|---|---|
| 推送时提示 `large files detected` | `data/`、`results/`、权重都已在 `.gitignore` 里，检查是否误加：`git rm -r --cached data` |
| 中文文件名在网页上乱码 | 不影响使用；如需修正：`git config core.quotepath false` |
| 忘记加 `.gitignore` 就 commit 了 | `git rm -r --cached . && git add . && git commit -m "chore: 应用 gitignore"` |
| 想改成公开仓库 | Settings → 最下方 Danger Zone → Change visibility |
| 图省事不想用 issue | 至少把 `.github/ISSUES_ALL.md` 贴到群公告，让每人认领 |

---

## 现在的仓库里有什么

```
ovd-detect/
├── README.md                 项目说明 + 协作流程
├── .gitignore                排除 data/ results/ 权重
├── .github/
│   ├── ISSUE_TEMPLATE/       新建 issue 的模板
│   ├── issues/               13 个已写好的 issue（含 front matter）
│   └── ISSUES_ALL.md         手动创建用的汇总版
├── docs/
│   ├── DATA_GUIDE.md         网络找图 + 裁剪 + 标注指南
│   └── PLAN_48H.md           48 小时执行计划
├── ovd/                      10 个核心模块
├── tools/                    图片整理 / 标注转换 / 评测汇总 / PPT 生成 / issue 生成
├── tests/smoke.py            纯逻辑自检
├── run_eval.py               批量评测入口
├── 开放词表检测_汇报.pptx      16 页汇报 PPT
└── 课程报告模板.docx           四人差异化报告模板
```