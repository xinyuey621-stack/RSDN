# GitHub 上传与复现流程

建议仓库名：`RSDN`。目标账号：`xinyuey621-stack`。
建好并公开后，项目地址才是：

`https://github.com/xinyuey621-stack/RSDN`

这是代码仓库链接，仓库首页会展示英文 README，足以提供审稿人要求的
代码可用性链接；无需另外开通 GitHub Pages。

## 1. 当前交付内容

上传压缩包解压后的 **RSDN 文件夹内部内容**。仓库根目录应直接看到
`README.md`、`run_rsdn.py`、`run_baselines.py`、`code/`、`data/` 等。
不要把整个原始研究目录上传，也不要只把 ZIP 文件作为仓库的唯一文件。

- 数据只有 `a_thaliana/edge_list.csv` 和 `c_elegans/edge_list.csv`。
- `pretrained/` 中四个张量是 712 的必要输入，均小于 3 MB，需要一起上传。
- 对比算法入口仅包含 JC、CN、PA、RA、Katz、DeepWalk、Node2Vec。
- `revision_rsdn/scalable_rsdn/` 是独立大规模图版本；没有打包其他数据。
- LE、Node2Vec2 是 712 内部依赖，不作为额外对比算法运行。

本次 GitHub 连接返回 403，错误文本为 `Sorry. Your account was suspended`，
因此没有完成线上创建或上传。连接没有成功返回登录身份，这不等于已确认
你的 `xinyuey621-stack` 账号被暂停；请以该账号的网页登录状态为准。

公开前还需要确认实际授权：DNE 上游 `LICENSE` 含 NoDerivs 条款，当前目录
没有发现允许发布该改编版本的单独授权记录。已保留原许可证和署名，没有
擅自改为 MIT。数据再分发条件也没有独立记录，具体说明见
`THIRD_PARTY_NOTICES.md`。本地整理包不代表这些授权已落实。

## 2. 网页上传

1. 登录 GitHub，打开 [新建仓库页面](https://github.com/new)。
2. Owner 选择 `xinyuey621-stack`；Repository name 填 `RSDN`。
3. Description 可以填：`Core RSDN implementation, Atha/Cele examples, selected baselines, and a scalable variant.`
4. 面向审稿人公开时选择 **Public**。不要初始化 README、.gitignore 或额外许可证，包内已有对应文件。
5. 点击 **Create repository**。
6. 在空仓库页面选择 **uploading an existing file**；已有文件的仓库使用 **Add file → Upload files**。
7. 将解压后的 RSDN 文件夹内的文件和子目录拖入，确认 `README.md` 位于仓库根目录。
   请同时保留隐藏文件 `.gitignore`。单个文件均低于网页上传的 25 MiB 限制。
8. 提交说明填写 `Release RSDN core implementation and Atha/Cele examples`，完成提交。
9. 退出登录或用无痕窗口访问仓库，确认 README、代码和两份数据可公开读取。

网页操作以 [GitHub 创建仓库说明](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)
和 [上传文件说明](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
为准。首次创建后的链接验证完成前，不要在论文中写“代码已公开”。

## 3. Git 命令上传

先按上一节创建一个空仓库，再在**解压后的 RSDN 目录**执行：

```bash
git init -b main
git add .
git status --short
git commit -m "Release RSDN core implementation and Atha/Cele examples"
git remote add origin https://github.com/xinyuey621-stack/RSDN.git
git push -u origin main
```

首次推送按 GitHub 提示在本机完成登录认证，无需向聊天窗口提供密码或令牌。
如果该仓库已经有自己的提交，请使用 GitHub 网页或先克隆已有仓库，再复制
这份交付包的内容；上面的命令针对新建空仓库。

可在 GitHub 右侧 About 填写描述，并添加 `graph-embedding`、`link-prediction`、
`protein-interaction` 等主题。审稿时建议创建一个固定版本，例如 `v1.0.0`，
并保留对应提交号，便于定位审稿所用版本。

## 4. 读者复现

从仓库根目录执行：

```bash
conda env create -f environment.yml
conda activate rsdn
python run_rsdn.py --dataset a_thaliana --check-inputs
python run_rsdn.py --dataset c_elegans --check-inputs
python -m unittest discover -s tests -v
```

有可用 NVIDIA GPU 时运行小图主算法：

```bash
CUDA_VISIBLE_DEVICES=0 python run_rsdn.py --dataset a_thaliana
CUDA_VISIBLE_DEVICES=0 python run_rsdn.py --dataset c_elegans
```

运行指定的七种基线：

```bash
python run_baselines.py --dataset a_thaliana
python run_baselines.py --dataset c_elegans
```

运行大规模图版本的 CPU 功能检查：

```bash
python -m pip install -r requirements-scalable.txt
bash scripts/smoke_scalable.sh
```

真实大图的完整命令、数据按需下载方式和冻结模型复测方法见 `SCALABLE.md`。
大图代码是单独的可扩展变体，与 712 的预训练、采样、损失和下游预测器存在
差异，报告时需要标明版本。本包仅附 Atha/Cele 数据，没有把大图数据打包。

## 5. 论文和回复审稿人的英文表述

以下文字只能在仓库已公开、链接验证成功后使用；还应按最终实际上传范围调整：

> The core implementation of RSDN, example data for A. thaliana and C. elegans,
> the JC, CN, PA, RA, Katz, DeepWalk, and Node2Vec baselines, and the scalable
> RSDN variant are available at https://github.com/xinyuey621-stack/RSDN.

回复审稿人时可写：

> We have prepared a public repository containing the RSDN core implementation,
> the A. thaliana and C. elegans example data, the specified heuristic and
> random-walk baselines, and a separate scalable variant. The repository includes
> environment specifications, executable commands, and a description of the
> reproduction scope and limitations. The repository is available at
> https://github.com/xinyuey621-stack/RSDN.

不要将本次检查写为“已经完整复现论文最终数值”。已有预训练张量的历史划分
和行顺序生成记录仍不完整，当前打包检查也没有完成 712 的真实数据全量训练。
具体已验证项目以 `VALIDATION.md` 为准。
