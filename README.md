# 基于蚁群算法的 VRPTW 路径规划（毕设实验代码）

Solomon 标准算例上的 **带时间窗车辆路径问题（VRPTW）**：贪心 / **蚁群（ACO，含热启动、候选列表、2-opt）** / 遗传（GA）/ 模拟退火（SA），支持 **批量实验导出 CSV** 与 **matplotlib 出图**。

## 环境要求

- **Python 3.10+**（建议与开发环境一致）
- 依赖见 `requirements.txt`（主要为 `numpy`、`matplotlib`）

## 安装依赖

在项目**根目录**（本文件所在目录）执行：

```bash
python -m pip install -r requirements.txt
```

若系统使用启动器，可将 `python` 换成 `py`。

## 数据文件

将 Solomon **100 客户** VRPTW 算例（`.txt`）放入：

```text
data/solomon/
```

可从 [SINTEF Solomon benchmark（100 customers）](https://www.sintef.no/projectweb/top/vrptw/solomon-benchmark/100-customers/) 下载整包解压。本仓库若已包含 `data/solomon/*.txt`，则克隆后可直接运行。

## 运行方式

在 **`src`** 目录下执行（保证包 `delivery_planner` 可被找到）：

```bash
cd src
```

**单次实验（出路径图、收敛曲线、柱状图、动态对比图等）：**

```bash
python -m delivery_planner.main --instance c101
```

快速试跑（缩短迭代）：

```bash
python -m delivery_planner.main --instance c101 --quick
```

**批量实验（多算例 × 多种子，导出 `batch_details.csv` / `batch_summary.csv`）：**

```bash
python -m delivery_planner.batch_run
```

自定义算例与随机次数示例：

```bash
python -m delivery_planner.batch_run --instances c101,c201,r101,rc101 --seeds 5 --out my_run
```

结果目录：`results/<子目录>/`（根目录下 `results/` 已被 `.gitignore` 忽略，需本地运行生成）。

## PyCharm

将项目根目录打开为工程；将 **`src` 标记为 Sources Root**；运行配置 **Module name** 填 `delivery_planner.main` 或 `delivery_planner.batch_run`，**Working directory** 设为项目根或按上文在终端 `cd src` 运行。

## 项目结构（简要）

```text
sequential planning/
├── README.md
├── requirements.txt
├── data/solomon/          # 算例 .txt
├── data/generated/        # 可选：自生成数据
├── src/delivery_planner/  # 源码包
└── results/               # 运行输出（默认不提交 Git）
```

## 上传到 GitHub（第一次）

### 1. 注册并登录

在 [github.com](https://github.com) 注册账号并登录。

### 2. 新建空仓库

网页：**New repository** → 填写仓库名（如 `vrptw-aco-thesis`）→ **不要**勾选 “Add a README”（本地已有 README 时再推送即可）→ Create repository。

### 3. 在本机安装 Git（若尚未安装）

下载安装：[Git for Windows](https://git-scm.com/download/win)。安装完成后打开 **Git Bash** 或 **PowerShell**。

### 4. 初始化并推送（在项目根目录执行）

把下面命令里的 `你的用户名` 和 `仓库名` 换成自己的：

```bash
cd "f:\sequential planning"
git init
git add .
git status
git commit -m "Initial commit: VRPTW ACO thesis code"
git branch -M main
git remote add origin https://github.com/你的用户名/仓库名.git
git push -u origin main
```

首次 `git push` 时 GitHub 会要求登录：可用 **浏览器授权** 或 **Personal Access Token**（令牌当作密码，不要用账号密码）。

### 5. 之后有修改再上传

```bash
cd "f:\sequential planning"
git add .
git commit -m "描述本次改了什么"
git push
```

### 可选：用 GitHub Desktop

若不想用命令行，可安装 [GitHub Desktop](https://desktop.github.com/)，**Add Local Repository** 选择 `f:\sequential planning`，填写摘要后 **Publish repository**。

---

**说明**：若 `data/solomon` 中文件很多、不想上传，可从仓库删除该目录后提交，并在 README 中保留上述 SINTEF 下载说明，由他人自行解压数据。
