# 用单棋手的 15 盘历史预测下一盘 Blitz 胜和负

**Chess.com Option A 实施手册 · 150K Transformer · v1.0 · 2026-12-19**

目标是让同一套小型 Transformer 分别读取每位棋手的赛前历史，预测该棋手下一盘的胜、和、负概率。用同一批原始对局比较四种训练权重，最终在 2026 年 Titled Tuesday（下文简称 TT）检验泛化能力。

**先做 500 个账号的试抓。** 清洗后先看可用局数、完整历史比例和高分段覆盖，再分批扩大到约 500 万盘。第一轮不人为平衡等级分，不人为平衡胜和负。文末提供可提取的 Python 参考程序和纯合成数据测试。真实名单、赛前分证据和赛事边界需要按本文核对。文中没有真实模型成绩。

| 读者 | 先做什么 | 交付物 |
|---|---|---|
| 项目负责人 | 阅读第 0 节，签定日期、样本单位和开发用赛事 | 一份不可随测试结果改变的实验配置 |
| 数据工程师 | 按 1.1 至 1.10 完成名单、档案、核验、索引与窗口 | 冻结的原始快照、审计报告和二进制训练集 |
| 训练工程师 | 按 2.1 至 2.6 执行同初始化四组实验 | 四个检查点、逐步日志、验证结果与定版步数 |
| 评估人员 | 按第 3 节锁定 2026 赛事、回放、比较与出表 | 逐局概率、覆盖率、分赛事结果、主结论与限制 |
| 首次运行者 | 在第 1 节提取附录程序，先跑离线自测 | 看到四组通过同一套测试，再接真实数据 |

**阅读顺序**　[实验口径](#spec) · [数据清洗](#data) · [四组训练](#training) · [最终测试](#testing) · [交付检查](#release) · [来源](#sources) · [程序附录](#code)

<a id="spec"></a>

## 0. 实验口径

### 0.1 每次推理只问一个问题

给定棋手 A 的最近 15 盘已结束的 Standard Blitz，以及即将开局时 A、B 双方的 Blitz 等级分和时控，估计 A 获胜、和棋、失利的三个概率。A 可以执白或执黑。训练、验证、推理均用固定顺序 `[W, D, L]`，类别索引为 `[0, 1, 2]`。模型的 W 永远指当前观察的棋手赢。

例如 A 为 2500 分，B 为 2400 分，本盘 A 获胜。下面两行可以来自同一盘棋。

| 视角 | 历史 | 本盘分差 | 本盘均分 | 标签 | 权重依据 |
|---|---|---:|---:|---|---:|
| A | A 在开局前最近 15 盘 | +100 | 2450 | W，索引 0 | 2500 |
| B | B 在开局前最近 15 盘 | −100 | 2450 | L，索引 2 | 2400 |

如果只抓齐 A 的历史，保留 A 的样本。不能用从 A 的档案里偶然找到的 B 的几盘棋拼成 B 的历史。双方各有一份输入时，共用同一个模型、分两次推理。两条记录共享一个真实结果，评估时按对局归并。

### 0.2 哪些已经确定，哪些是首版默认值

| 已确定的研究设计 | 实施含义 |
|---|---|
| 只看 Chess.com Standard Blitz | `rules == "chess"` 且 `time_class == "blitz"`。排除 Bullet、Rapid、Daily、Chess960 等。Blitz 内部不限定单一时控 |
| 不看颜色、棋谱走法和当前局局面 | 只解析元数据与 PGN 标签头。颜色仅供还原结果、匹配账号和白方报告。用户名、ID、轮次、TT 标识、称号、开局、走法、FEN、时钟消耗、准确率、时长、对局结束原因都不输入模型 |
| 单方 15 盘历史 + 当前对局 | 每步一盘棋，同一个模型预测任意一方。保留真实时间顺序，主实验必须有完整的 15 盘 |
| 150K 模型、四卡四组 | 单模型 151,811 个可训练参数。每卡独立进程，分别为无权重、线性、指数、本人分 ≥2300 |
| 权重依目标本人赛前等级分 | 不按双方均分加权，不按历史对手分加权。门槛只决定这个目标视角是否训练 |
| 数据先清洗、再统计 | 不设分段上限、不重采样高分对局、不复制和棋。四组使用一个数据快照 |
| 2025 年底为训练边界，2026 年只在 TT 上测试 | 2026 年不可用于选择棋手、拟合预处理、调参或选择权重。测试期间只允许更新已知历史 |

下列均为**首版工程默认值**，用于让实验可以直接执行。修改时先记录理由并统一变更四组。采用 2024 年赛事作为名单来源，2025 全年为目标局池，2024 年档案用来补历史。保留 rated 和 unrated 的合格 Standard Blitz，分别统计。完整窗口不足 15 盘的目标不进主实验。指数权重每 500 分翻倍。首轮种子 42，建议用 43、44 复核。训练数值配置见第 2 节。

### 0.3 统一时间边界

时间一律换算为 UTC 秒，区间左闭右开。按开局时间分配目标局，训练标签必须在所属区间结束前已知。跨边界且未完赛的局不作该段目标，完赛后可作为未来已知历史。跨月下载则按**完赛月份**定位。

| 用途 | UTC 区间 | 可做什么 |
|---|---|---|
| 选人和历史预热 | 2024-01-01 至 2025-01-01 | 建候选名单、补足最早窗口。更早的档案可用于预热，不计入 500 万目标 |
| 开发训练 | 2025-01-01 至 2025-11-01 | 所有核心棋手的合格目标视角，拟合标准化和权重均值 |
| 开发验证 | 2025-11-01 至 2026-01-01 | 主要看同期完整 TT 赛事，普通 Blitz 留作分布和泛化检查 |
| 最终重训 | 2025-01-01 至 2026-01-01 | 方案锁定后，核心棋手的训练和年末验证期目标合并，重新估计训练统计量 |
| 最终测试 | 2026-01-01 至 2027-01-01 之间已完赛、已列入清单的 TT | 冻结模型后一次性评分。尚未举办的赛事不得写成已经测过 |

2025 年 9 月 2 日，TT 从 3+1 改为 5+0。选择 11–12 月做验证，能让开发人员在冻结测试前看到同类赛事。保留全部 Blitz 时控的历史。训练清单与 TT 验证清单可以共享棋手，训练目标和验证目标不得共享同一局。

已用于早期开发或已反复查看过结果的 2026 赛事单列为 `seen`，至少包括 **2026-12-15**。对其他曾经调过模型或用于试验的场次做同样处理。可报告全体已收集 2026 TT 的描述性结果，但主测试只报告未用于开发的场次。若无法找到未触碰赛事，明确标为回顾性评价。

### 0.4 三个数量分别记账

- `G_raw` 为选定时间内按全局对局 ID 去重的原始 Standard Blitz 局数。两个账号下载到同一盘只计一盘。
- `G_usable` 为 2025 年至少有一个合格目标视角的独立对局数。**约 500 万**以此为扩容预算，达到后完成当前整批账号再停。若只能取得 500 万原始局，也要另外报告可用局数。
- `N` 为可训练的棋手视角条数。若有一个可用视角的局数为 G₁，有两个的为 G₂，则 G_usable = G₁ + G₂，N = G₁ + 2G₂。对每条视角再按本人赛前分统计 `N_high`。不能预设 500 万盘必然产生 1000 万条样本。

<a id="data"></a>

## 1. 数据抓取与清洗

### 1.1 建环境，先跑离线自测

参考环境为 Linux、Python 3.11 或 3.12。以下命令均从项目根目录运行。本仓库已经按 `docs/CODEX.md` 将十个程序整理在 `data_processing/`、`train/` 和 `test/` 中，不要再次提取到单一 `src/` 目录。

```bash
mkdir -p inputs/lists raw indexes packs runs reports logs
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip freeze > reports/environment-local.txt
python -m compileall -q data_processing train test
python -m test.smoke > logs/smoke.log 2>&1
tail -n 1 logs/smoke.log
```

远端 GPU 主机在 `~/game_predictor` 下使用 Miniconda `predictor` 环境。首次创建环境时执行 `CONDARC=.condarc ~/game_predictor/miniconda3/bin/conda env create -f environment.yml`，再用清华 PyPI 镜像安装 `requirements.txt`，最后按下方的 CUDA 11.8 命令安装 PyTorch。已有环境不重复创建。

```bash
source "$HOME/game_predictor/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip freeze > reports/environment-remote.txt
python -m compileall -q data_processing train test
python -m test.smoke > logs/smoke.log 2>&1
```

最后一行应以 `PASS: 4 modes` 开头。自测构造两个虚拟账号，包含反序、重复局、Bullet、跨年预热和缺失月份。预期得到 74 条训练视角、36 条验证视角、18 盘验证局，门槛组有 37 条训练视角。自测使用明确设定为赛前值的合成 PGN 头。**合成测试通过不等于公开档案中的 PGN 头已验证。**

| 目录 | 存放内容 |
|---|---|
| `inputs/` | 赛事来源、名单、真实等级分核验记录、排除清单、TT 对局清单 |
| `raw/` | 按快照、账号 ID、完赛月份保存的原始压缩 JSON 和档案索引 |
| `indexes/` | 每个快照一份 SQLite 数据库，存对局、棋手视角归属、缺口与冲突 |
| `packs/` | 只读、定长、可内存映射的训练或评估样本。五百万条约 3.06 GB |
| `runs/` | 每次实验独立目录，保存模型、配置、日志和所选步数 |
| `reports/`、`logs/` | 审计表、覆盖率、结果、运行日志和版本指纹 |

### 1.2 第一批棋手怎么选

**原则**　先选棋手，再取完整月份。TT 名单用于覆盖高分棋手，Arena Kings 和普通公开 Arena 用于覆盖更多分段。四组实验共享一次抽样。此抽样会偏向赛事活跃棋手，不能外推为 Chess.com 全站的均匀样本。

1. 从 [2024 TT 历史赛事目录](https://github.com/cmgchess/Titled-Tuesday-Data/blob/main/details/2024.md) 取比赛链接和完整排名名单。保留赛事链接、日期、公开人数和名单来源。不要只取网页排名前十或第一页。
2. 从 [2024 Arena Kings 赛事汇总](https://www.chess.com/article/view/arena-kings-2024-results) 选取各月比赛。再补入 2024 年普通 3+0、5+0 公开赛事。尽量覆盖工作日、周末、不同 UTC 时段。同一账号多次出现只进一次候选池。
3. 先用下面四个真实赛事作接口检查。完成正式试抓之前，把最终选定的 2024 赛事都写进同一份清单，然后冻结清单。来源变化会改变随机顺序，不在已有快照目录直接更换清单。
4. 参赛账号统一小写并去除空格。按 `SHA256("42|" + username)` 排序，取前 500 个候选。通过资料接口取得稳定的 `player_id` 再去重。记录无法解析和改名账号。若需要 500 个独立可解析账号，沿固定排序顺延补足，不能按是否活跃、胜率或是否出现在 2026 年 TT 中挑人。
5. 若候选池不足，先追加更多 2024 公开赛事。仍不足时，可将这些账号在 2024 年遇到的对手去重后单独形成第二个候选池，用相同方法抽取。保留 `source=opponent_2024` 并报告占比。不要无限递归。

下列是首轮来源清单。`registered` 保留赛事页登记人数；它不能直接当作实际参赛名单。`expected` 必须与核验后的完整参赛用户名数一致。若两者不同，在 `inputs/roster_differences.csv` 记录两种数量、核验来源和差异原因，不能静默改数。

```csv
slug,source,expected,registered
early-titled-tuesday-blitz-december-17-2024-5287647,TT,767,783
arena-kings-3826681,ArenaKings,1425,1487
50-blitz-3898581,Open5,1713,1746
30-blitz-3907989,Open3,998,1033
```

`slug` 是赛事页面 URL 的最后一段。官方文档列出 `GET https://api.chess.com/pub/tournament/{slug}` 及 `players` 数组。**这四场旧赛事的接口完整性没有实测确认。** 使用可识别的 User-Agent。项目负责人选择不提供联系人邮箱，因此本次使用 `BlitzWDL/1.0`；若以后有公共项目联系方式，可通过 `CHESS_CONTACT` 附加。不可把访问令牌或账号密码放进该值。

`roster.py` 会先读赛事端点，再按端点返回的 `rounds` URL 串行读取每轮参赛者并去重。只有全轮次并集与核验后的 `expected` 一致，才会生成候选名单；每轮原始响应缓存在 `inputs/lists/<slug>_rounds/`，完整名单另存为 `inputs/lists/<slug>.csv`。如果总数仍不符，停止并按下方说明改用可核验的完整排名文件。

```bash
python -m data_processing.roster inputs/sources.csv inputs/lists inputs/cohort.csv
wc -l inputs/cohort.csv
head -n 3 inputs/cohort.csv
```

若旧赛事接口和轮次接口不可用、仍只返回部分人或人数不符，优先使用公开历史排名文件或可核验的完整导出。把每场名单独立保存成 `inputs/lists/<slug>.csv`，首行只有 `username`，其余每行一名棋手。程序优先使用该文件。人数差异若来自退赛、排名文件去重等，另存差异说明，核实完整口径后再更改 `expected`。拿不到可靠名单则更换这场来源并记录原因。不要使用当前排行榜或 2026 年参赛名单来填补。

### 1.3 账号档案与下载策略

Chess.com 的公开月档案按账号获取。以下四个路径均相对 `https://api.chess.com/pub/`。

| 请求 | 用途 | 需要注意 |
|---|---|---|
| `player/{username}` | 确认规范用户名与 player_id | 同一账号改名时以稳定 ID 对齐，不能凭相似昵称合并 |
| `player/{username}/games/archives` | 列出可用月份 | 这是公开档案的覆盖清单。保留抓取时间和原始索引证据 |
| `player/{username}/games/{YYYY}/{MM}` | 取该完赛月份的全部棋局 | 一次拿全月，再在本地筛 Standard Blitz。按月份补历史，无需逐局请求 |
| `tournament/{slug}` | 辅助校验参赛者和赛事信息 | 不能预设历史赛事都能得到完整返回 |

**先取 3 个候选检查，再扩到 500。** 以下按固定排序取前缀，重跑会对已落盘的完整账号月份校验哈希并复用。为避免丢失子命令失败状态，含管道的命令使用 Bash。

```bash
set -euo pipefail
python -m data_processing.collect inputs/cohort.csv raw/pilot --limit 3 | tee logs/first3.log
python -m data_processing.collect inputs/cohort.csv raw/pilot --limit 500 | tee logs/pilot.log
python -m data_processing.index_games raw/pilot indexes/pilot.sqlite | tee logs/index-pilot.log
python -m data_processing.diagnose indexes/pilot.sqlite | tee reports/rating-pilot.txt
```

默认 `--lo 2024-01 --hi 2026-01`，从 2024 年 1 月到 2025 年 12 月。2024 年只补历史。先抓完整预热期可简化缺口判断。资源紧张可从最近月份倒推，保证目标前有连续 15 盘后停止，另存实际覆盖起点。没有充足历史就少生成样本。

**断点与故障处理**

- 由一个进程串行请求。使用可识别的项目 User-Agent，设置连接和读取超时。若提供公共项目联系方式，可附加到 `CHESS_CONTACT`。不要让四张卡各自下载。训练进程只读本地文件。
- 对 429 遵守 `Retry-After`，持续受限则停止并延后。网络错误和 5xx 用带随机抖动的指数退避，最多尝试 6 次。对 401、403 停止检查访问。对 404 先核对账号是否改名和路径。410 永久记录，不反复请求该 URL。
- 每个 `raw/<snapshot>/<player_id>/` 中保存 `YYYY-MM.json.gz` 和 `index.json`。索引包含账号、请求区间、抓取时间、成功月份的行数和 SHA-256、失败月份原因。写入临时文件后原子重命名。
- 只有正确解析的档案清单才能支持“该月未列出任何公开对局”的判断。已列出的月份下载失败、截断、返回结构异常、哈希不符，都算缺口。若另一来源确证未列出月份有比赛，立即标记矛盾并补抓，不跨矛盾拼窗口。
- 参考程序在账号完成后提交索引。若在一个账号中途退出，重启可能重新抓当前账号的部分月份。网络失败或账号未解析都要记入日志。已确认 410 的账号或月份在下一轮前列入本地停用清单，保留缺口，不反复请求。
- 数据交付前复制或只读冻结整个快照，保存候选名单、未解析名单、归档哈希和日志。修复缺月后重新建立新版本索引与样本，不能在训练过程中覆盖文件。

### 1.4 只保留可用的 Standard Blitz

**先记录原始顺序和错误，再过滤。** 以下分成“可以跳过”和“必须断开”两种情况。这个区分决定了连续 15 盘是否可信。

**月档案键不一定等于 UTC 完赛月份。** 本项目试抓中，65 条记录的档案文件月份与 PGN/`end_time` 的 UTC 月份不同，但 PGN 开局时间都早于完赛时间。保留它们的原始档案月份供审计；时间线使用 PGN `UTCDate`/`UTCTime` 作为开局、`end_time` 作为完赛，不因跨 UTC 月份而丢弃整月。

| 情况 | 对序列的处理 |
|---|---|
| 已确认 Bullet、Rapid、Daily、Chess960 等 | 跳过，不破坏 Blitz 连续性 |
| 同一局在两个账号的档案出现，关键字段一致 | 全局只存一条局记录，分别保留两个账号的档案归属 |
| 取消、轮空、未实际开局 | 已可靠确认为未下棋时不算一盘。不能确认是否实际开局时保守中断。参考程序对明确列入 blocked 的记录一律中断 |
| 正常将死、认输、超时、真实对局掉线负 | 计入。不能因为局短、结果爆冷、被时间击败就删除 |
| 一盘真实 Blitz 缺有效赛前分、时控、身份、开始时间或结果 | 当前局不能作为目标，也不能静默跳过去。清空这名棋手的窗口，重新累计 |
| 同一 game_id 有冲突、完赛时间相同不能排序、账号归属冲突 | 隔离。保留原始证据并复核，未解决前中断 |
| 已有档案月份缺失、某行无法定位到时间轴 | 该月保守标为缺口。受影响的棋手不得跨月缺口拼窗 |

**字段字典**

| 原始信息 | 清洗方式 | 使用范围 |
|---|---|---|
| `url`、可用的局 UUID | 以稳定 live game ID 为全局键。参考代码接受 `/game/live/<数字>` 和 `/live/game/<数字>`。其他形式先核验再加解析器 | 去重与追溯 |
| `white/black.username`、`player_id` | 规范化大小写，以本人档案确认视角。旧名和新名需有证据对应 | 联结，不作为模型特征 |
| `rules`、`time_class` | 精确匹配 `chess` 和 `blitz`。不要靠自己设 180 秒阈值分类 | 筛选 |
| `time_control` | `180` → (180,0)，`180+1` → (180,1)，`300+3` → (300,3)。单位均为秒。无法解析的格式隔离 | 输入 |
| `rated` | 布尔值，保留用于对比覆盖情况和评级审计 | 审计，不输入 |
| PGN 头 `UTCDate`、`UTCTime` | 核实含义、时区与顺序后合成开局 UTC 时间。不能由双方起始钟数倒推 | 时间切分 |
| `end_time` | 完赛 UTC 秒，要求开局早于完赛。归档文件月份和 UTC 月份的差异只作审计 | 控制历史可见性及真实完赛顺序 |
| `white.rating`、`black.rating`、PGN 等级分 | 分别保存为候选原值，依 1.5 独立核验。最终统一成 `rw`、`rb` | 只有已核验的赛前分参与建模 |
| `white.result`、`black.result` 和 PGN `Result` | 双向交叉检查，先生成白方标签，再转本人视角 | 当局监督值或已完赛历史 |
| `tournament`、赛事清单 | 精确匹配赛事 ID，核验完整性，避免按星期或时控猜测 | 分组，不输入 |

**结果映射**　PGN `1-0`、`1/2-1/2`、`0-1` 依次映射白方索引 0、1、2。白方视角标签为 `yw`，黑方视角标签为 `2-yw`。一方 `win` 需与另一方的合法失败码成对。双方和棋码可不同，例如时间耗尽但对手无合法将死材料。未知码、`*`、双方矛盾不得默认记为和棋。

参考代码对原始身份或编码采用保守策略。比如因改名导致 PGN 名与 JSON 名不一致，先标记异常。若官方账号 ID 和历史别名映射已确认，制作有审计记录的规范化副本，随后重新建索引。不要直接放宽所有身份检查。

### 1.5 核验赛前等级分与真实开局时间

Chess.com 官方月档案文档把 JSON 双方的 `rating` 标为完赛后的值，且对该接口示例中的 `start_time` 注明仅用于 Daily。实际数据源和年代可能存在差异。**不能将当前盘 JSON 等级分直接当作赛前分。PGN 的 WhiteElo 和 BlackElo 也需要独立验证。** 不能用“模型准确率不错”判断字段是否正确。

假设 A 上一盘结束后 2500，本盘胜后 2508。若当前 token 填 2508，历史里又能恢复原来的 2500，模型便可能通过更新方向猜出结果。错误同时影响输入、加权和 2300 门槛。

#### 1.5.1 先做小样本审查

1. 只在开发训练期检查。建议覆盖至少 50 个账号、多个分段、多个时控、跨月和普通/赛事对局。建议先看 1000 对相邻的计分 Blitz，再挑出有变分、连续胜负交替及跨月的案例人工核实。数字是抽查预算。
2. 记录 `player_id, game_id, start, end, PGN候选分, JSON候选分, 上一局已核实赛后分, 独立赛前证据, result`。独立证据优先取赛事方注明为开局时的逐局记录，或提前留存的同一盘赛前快照。赛后排名、当前个人资料、不同平台或 FIDE 等级分不能替代。
3. 对每个候选字段 R 检查相邻差值 Rᵢ − Rᵢ₋₁ 与前一局及本局结果方向的对应程度。若变化主要跟随本局，优先怀疑它是赛后分。对无变分、非计分、和棋、退款、断档、临时评级分别检查。这个诊断只能提示风险，不能证明字段定义。
4. 同样核对 `UTCDate + UTCTime` 是否为开局时刻。检查跨午夜、跨月、极短局、连续连赛。若来源只给结束时间，先从可信的赛前记录补开局时间，无法补全则不出该局主样本。
5. 把抽查按来源和年份写入 `reports/field_audit.csv`。至少列出字段、样本数、能独立核验的数量、一致数、不一致原因、是否允许、适用日期和核验人。2026 年复核字段定义不看模型成绩、不根据测试结果改模型。

`diagnose.py` 仅在 2025 年 1–10 月给出辅助统计，忽略有已知月份缺口的账号。若合格配对为 0，先修复数据范围。即便 PGN 等于 JSON 的比例接近 100%，也不能据此证明两者是赛前值。

#### 1.5.2 选择可追溯的等级分来源

| 路径 | 启用条件 | 具体操作 |
|---|---|---|
| A. 独立可信的开局等级分表，默认推荐 | 能把每盘双方的真实赛前分与 game_id 精确联结 | 生成 `pre.csv`，调用 `pack.py --pre 文件`。未匹配的真实局中断历史 |
| B. 经核验的 PGN 头 | 对数据来源、年代、计分状态和时控的核验均支持赛前含义 | 才能使用 `--verified-headers`。只在部分时期可信时改走 A，仅输出核验通过的行 |
| C. 只掌握已知的上一盘赛后分 | 已确认历史字段为赛后，且此前档案完整 | 可作为单独标注的“最近已知等级分”代理实验。必须对双方分别处理，不能冒充已验证的实际赛前分 |
| D. 赛前分无可靠来源 | 头部语义不明、资料相互矛盾、无可追溯记录 | 停止生成受影响样本，继续清洗其他档案。主实验不得用本局赛后分填补 |

`pre.csv` 的列名和顺序必须如下，示例数据为虚构值。各快照使用独立文件。**覆盖目标和全部预热/历史对局**，不能只填 TT 目标。

```csv
g,rw,rb
120000001,2432,2380
120000002,2383,2410
```

若另做 C 方案，将每名棋手的同一 Blitz 评级池按完赛时间建立索引。对每局开局 t，分别查双方在 t 前最后一个已公开、已核实的评级状态。只有在中间没有缺失、改分无法解释或时间冲突时才可用作代理。另一方只需要回查等级分，**不需要另外构造其 15 盘模型输入**。若缺对手此前状态，按需补抓其相邻月份，不得用他的本局赛后分或下一局资料填补。该方法可能受到退款、人工调分等影响，另存表并单列结果。

禁止用比赛胜负倒推本盘赛前分，禁止用本局之后的账号历史拟合本局输入。不得以升分或降分作为当局输入。允许离线审计使用历史结果定位字段含义，但审计统计不得作为特征。

### 1.6 连续 15 盘的生成规则

先完整地保留本人时间线，再决定哪一盘能做目标。所有视角按 `(player_id, game_id)` 唯一。全局对局表 `games` 只存一次比赛，`owners` 只承认该账号自己月档案里的归属，`spans` 保存请求区间，`gaps` 保存缺失月份。由此既可避免全局重复计数，又不会误删另一方的视角。

**按人独立回放**

1. 每个账号创建一个最多保存 15 条的队列，按完赛时间升序回放已核实的 Standard Blitz。真实顺序不能靠 game_id 大小猜测。
2. 遇到缺口、无效真实局或时间冲突，按 1.4 清空队列。参考程序保守处理同秒衔接和重叠。若上一盘完赛时间达到或晚于本盘开局，本盘不作目标，确认为有效的本盘在完赛后可重新开始积累。
3. 处理当前局 g 时，先检查队列是否正好 15 条，最晚完赛时间是否严格小于 g 的开局时间，历史中是否没有 g，16 个 ID 是否各不相同。
4. 满足条件且 g 位于目标清单时，用队列从旧到新生成 15 个历史 token，最后追加 g 的赛前 token。当前结果三列全是 0，标签独立存放。即便 g 因训练筛选条件没有被选作目标，也要保留它在后续真实历史中的位置。
5. 只有完成上一步后才把 g 的已知真实结果编码进新的历史 token，弹出最老一条。队列不因月末、颜色变换、TT 轮次或 2300 分界而清空。
6. 在验证和测试中执行同一顺序。较早的 TT 轮次在真实完赛后可作为后轮历史。这个设定模拟逐盘开局前预测。若业务要求在整届开始前一次性预测，则应另外冻结首轮前历史，不能混报。

| 场景 | 结果 |
|---|---|
| 同一人有 1000 盘连续合格 Blitz，无预热 | 最早 15 盘只作上下文，从第 16 盘得到 985 条视角样本 |
| 2024 年末有 15 盘完整预热，2025 年有 1000 盘合格局 | 最多得到 1000 条 2025 目标视角 |
| 二月份下载失败，三月份有 20 盘有效 Blitz | 三月第 1–15 盘重建历史，第 16–20 盘可生成 5 条 |
| 最近 15 盘中有 3 盘 Bullet | 只在 Standard Blitz 序列上计数，继续向前取足 15 盘 Blitz |
| 当前本人 2299，下一盘 2302 | 第一盘不参加门槛组训练，但第一盘完赛后可进第二盘历史 |
| 同一盘 A 有 15 盘，B 只有 8 盘 | A 视角可用，B 视角缺失，不能复制 A 或填假历史 |

这给出的保证限定在可追溯的公开档案范围内。平台未公开的对局、账号改名失联或源数据遗漏，都不能凭程序推断出来。记录“档案覆盖完整”和“已找到 15 条记录”两个不同状态。

### 1.7 编码、打包与试抓验收

历史时点所有字段都使用那一盘当时的值。设 R 为本人该局赛前分，O 为该局对手赛前分。分差为 R − O，均分为 (R + O) / 2，均分不要取整。以下是尚未标准化的原始输入。

| 索引 | 特征 | 历史 token | 当前 token |
|---:|---|---|---|
| 0 | elo_diff | 本人减对手 | 本人减对手 |
| 1 | elo_mean | 双方平均分 | 双方平均分 |
| 2–4 | W、D、L | 三列有且仅有一个 1 | [0,0,0] |
| 5 | base_sec | 基础秒数 | 当前已知基础秒数 |
| 6 | inc_sec | 每步加秒数 | 当前已知每步加秒数 |

例如本人 2450、对手 2401、3+1 的历史和棋为 `[49,2425.5,0,1,0,180,1]`。下一局本人 2451、对手 2501、5+0 的查询为 `[-50,2476,0,0,0,300,0]`。训练标签另存，模型看不到查询局的结果。

每条记录包括 `g` 对局 ID、`pid` 本人 ID、`side` 真实颜色（0 白 1 黑）、`y` 本人标签、`r` 本人赛前分、`t` 开局 UTC 秒、`eid` 赛事 ID、`hist[15]` 历史局 ID、`x[16,7]` 输入。只有 x 进入网络。r 只参与样本权重和审计。每条记录 612 字节，具体小端数据类型见附录 `pack.py`。准备核验后的等级分表再执行以下命令。

```bash
python -m data_processing.pack indexes/pilot.sqlite packs/pilot --pre inputs/pre-pilot.csv
python -m data_processing.audit packs/pilot/train.bin packs/pilot/blitz.bin | tee reports/pilot-audit.txt
```

需要额外隔离的局可传 `--blocked inputs/blocked.csv`，首行必须为 `g,reason`，每局一行。若已独立确认整批数据的 PGN 头可靠，可以用 `--verified-headers` **替换** `--pre inputs/pre-pilot.csv`。不要通过切换此参数来规避核验。每次打包必须选择新的输出目录。

**试抓必须完成的表**

| 表 | 每行内容 | 判断 |
|---|---|---|
| 账号清单 | 来源、候选顺序、账号 ID、解析状态、抓取月份、失败原因 | 报告请求人数、真正抓到人数和有有效窗口人数 |
| 原始数据 | 最初行数、非标准局、非 Blitz、重复局、冲突局、未知结果、缺失分数 | 各步骤的计数单位注明“原始行、独立局或视角” |
| 高分覆盖 | 各分段视角数、独立棋手数、胜和负、四组总权重占比 | 核查门槛组是否被少数账号支配 |
| 历史覆盖 | 目标对局总数、零视角、一视角、双视角、缺档原因 | 确认未将缺档当作低活跃或真实零历史 |
| 成本 | 请求数、失败率、字节数、耗时、压缩后体积、局数/新增账号 | 估算扩容成本，避免按总人次直接外推 |
| 泄露审计 | 当前三列是否全为零、未来历史、交叉集合重复目标、评级来源 | 当局结果入 X、未来历史、交叉重复目标均必须为 0 |

附录的 `audit.py` 自动输出人数、视角、局数、分段和加权统计。归档来源、丢弃明细和人工证据需要结合索引与下载日志补充。推荐按本人分分为 [0,1000)、[1000,1500)、[1500,2000)、[2000,2300)、[2300,2500)、[2500,2700)、[2700,2900)、[2900,3100)、[3100,+∞)。再按绝对分差 0–49、50–99、100–199、200–399、400–599、600+ 分层查看，另列时控和 rated 状态。

**抽检 100 条窗口**　按固定随机种子选取，另加所有边界样例。用独立程序从原始月档案重筛该人开局前的比赛，核对最后 15 个 ID 与 `hist` 完全一致。逐项检查分差符号、和棋 one-hot、当前分恢复式 `mean + diff/2 == r`，以及所有历史 `finish < t`。凡发现未来信息或关键逻辑错误，先修复并重建全部受影响样本。

### 1.8 从试抓扩大到约 500 万盘

1. 沿已冻结候选顺序，每次追加 500–2000 名账号。这个批量是运行建议，可按请求耗时改变，不是等级分配额。
2. 用相同下载根目录和增大的 `--limit` 可复用已核验的月文件。它仍会重新查询已有账号的资料和档案清单。大规模运行时可把新增候选分成互斥的 CSV 文件逐批请求，输出到同一按账号分区的根目录。先确认同一 ID 不在两批重复写入。
3. 在每批后按全局 game_id 去重，计算新增可用独立局数。以最近几批的边际增量估算后续需求。若 500 人新增 15 万局，平均每人 300 盘，距 500 万还差 485 万时约还需 16,167 人。此例仅演示估算，实际使用增量而非假定每人均值固定。
4. 记录 `N_high` 和独立高分账号数。20 万高分视角是观察点，不是清洗门槛。若高分样本很少，仍然如实报告样本量、重复遍历次数和不确定性。门槛组为 0 时不能比较四组，先核查采集与筛选。
5. 达到约 500 万 `G_usable` 后，在当前批末冻结。若数据规模不足，记录实际数字。不要复制样本凑数。参考脚本按人处理，SQLite 为单机实现，批量导入与索引构建应放在本地 SSD。预留空间要包括原始压缩档案、SQLite、临时排序、约 3.06–6.12 GB 的样本和重训副本。
6. 下面将最终的核心快照目录命名为 `raw/core`。若继续使用 `raw/pilot`，把第一行输入替换成实际目录。不要把原始目录、验证专用补抓和测试补抓递归混合。

```bash
python -m data_processing.index_games raw/core indexes/core.sqlite | tee logs/index-core.log
python -m data_processing.diagnose indexes/core.sqlite > reports/rating-core.txt
python -m data_processing.pack indexes/core.sqlite packs/core --pre inputs/pre-core.csv
python -m data_processing.audit packs/core/train.bin packs/core/blitz.bin > reports/core-audit.txt
```

若额外按每月分块重建窗口，必须把上个分块已核验的最后 15 盘和缺口状态带入下月。最简单、误差最小的分片方式是按棋手 ID 分区，让同一玩家所有月份由同一进程处理。分片合并后仍需全局检查 game_id 唯一性和冲突。

### 1.9 单独构建完整 TT 验证和测试清单

**避免隐形选择偏差。** 核心棋手池可能只覆盖某场 TT 的一部分人。先独立确定该场所有实际对局，再给双方补档。不得只测“恰好已经在训练池里的人”。验证补抓不自动加入训练，测试补抓绝不反向扩充 2025 训练池。

- 开发时，从 [2025 TT 目录](https://github.com/cmgchess/Titled-Tuesday-Data/blob/main/details/2025.md) 列出 2025 年 11–12 月完整赛事。用官方赛事页核实 ID 和参与账号。单独生成验证账号表 `inputs/valid_people.csv`，至少一列 `username`。可复用 1.2 的名单程序。
- 最终模型和清单冻结后，才为 2026 已完赛 TT 执行同样操作。将已参与早期探索的赛事标为 `seen`。如赛事尚未完赛，等正式出表后作为整届加入，不按轮次切开。
- 为每届赛事建立独立的实际对局母表。优先使用可信的全轮对阵或赛事 PGN 导出的游戏链接，按 live game ID 去重。核验比赛日期、赛事 ID 与轮次。轮空、未下的弃权和取消单列。参赛人数乘以轮数再除以二不能代替真实局数。
- 如原始档案提供 `tournament`，按完整 slug 精确匹配。若缺失，使用已核验的赛事 ID 文件。只看“周二、5+0、双方有称号”会误收普通对局。每个验证/测试账号的历史仍包括普通 Standard Blitz。
- 保留报名人数、实际出场人数、实际对局母表局数、匹配到的局数、零/单/双视角分布。任何缺失都要进入分母并解释。

`inputs/valid_sources.csv` 为赛事清单。以下仅是格式示例，最后两列须替换为核验过的局数和文件路径。对局 ID 文件每行一个纯数字，无表头。若元数据的赛事字段已完整、独立总数已经核准，最后一列可留空。

```csv
slug,eid,split,expected_games,verified_ids
titled-tuesday-blitz-december-02-2025-EXAMPLE,12345,valid,100,inputs/verified/12345.txt
```

`eid` 采用赛事唯一数字编号。示例中的编号、局数均非真实数据。`events.py` 生成精确的 `g,eid,split` 清单。对局 ID 文件与归档中该赛事的已知对局不一致、出现重叠或总数不符时，先复核。

```bash
python -m data_processing.collect inputs/valid_people.csv raw/valid --limit 1000000 --lo 2024-01 --hi 2026-01 | tee logs/valid.log
python -m data_processing.index_games raw/valid indexes/valid.sqlite
python -m data_processing.events indexes/valid.sqlite inputs/valid_sources.csv inputs/valid_events.csv
python -m data_processing.pack indexes/valid.sqlite packs/ttdev --pre inputs/pre-valid.csv --events inputs/valid_events.csv
python -m data_processing.audit packs/core/train.bin packs/ttdev/valid.bin > reports/train-valid-audit.txt
```

`--limit 1000000` 表示对这个小名单全部处理，运行前确认名单行数没有超过上限。相同的 2025 年末 TT 可在 `blitz.bin` 和 `valid.bin` 同时出现，这是验证全集与目标子集的关系，不能把二者拼接成验证集或合并重训。两者与开发训练集的目标 ID 必须分别互斥。若没有一场可用的 2025 TT，停止按 TT 挑模型，先修清单与覆盖问题，不能临时用 2026 TT 代替。

### 1.10 数据交接前的硬检查

- [ ] 每个训练视角都有本人独立档案。同一 `(g,pid)` 仅一条，同一局至多两个相反视角。两条视角还原为白方后标签一致。
- [ ] 历史连续、去重、严格早于目标开局，当前局 ID 不在历史内。缺月、损坏文件、无分真实局和同秒边界均已做测试。
- [ ] 赛前等级分能追溯到证据，权重使用本局本人的原始分。无额外截断、按分段抽样和按结果抽样。
- [ ] 2025 核心数据、验证 TT 和测试 TT 分开存放。任何 2026 年结果、参赛名单、汇总统计都没有进入开发。
- [ ] 记录每一步排除原因和总数。保留原始清单、代码、二进制输入和哈希。四个进程读取相同的只读文件。

```bash
sha256sum data_processing/*.py train/*.py test/*.py inputs/cohort.csv inputs/valid_events.csv packs/core/train.bin packs/core/blitz.bin packs/ttdev/valid.bin > reports/dev.sha256
sha256sum -c reports/dev.sha256
```

<a id="training"></a>

## 2. 模型与四种加权对照训练

### 2.1 固定模型结构

训练问题是单个棋手在新比赛中的三分类条件概率。若历史为 H，本盘已知条件为 C，模型估计 `P(Y | H,C)`。网络没有玩家身份表、颜色嵌入、赛事嵌入、引擎评估或手工近期胜率。双方推理通过两条独立输入共用同一套参数。

| 模块 | 配置与输出形状 | 参数量 |
|---|---|---:|
| 输入 | float32，形状 [B,16,7]，B 为单卡 batch size | 0 |
| 线性映射 | 7 → 64，带偏置，输出 [B,16,64] | 512 |
| 可学习位置向量 | 16 × 64，从最早一盘至查询局逐位置相加 | 1,024 |
| 第 1–3 层 | 每层 4 个注意力头，单头维度 16，前馈 64 → 256 → 64，GELU，Pre-LN，Dropout 0.1 | 3 × 49,984 |
| 最终 LayerNorm | 读取第 16 个位置，64 维 | 128 |
| 线性输出头 | 64 → 3，输出 [B,3]，依次为本人胜、和、负 | 195 |
| **总计** | **151,811 个可训练参数** | **151,811** |

只有最后一个位置有监督损失。其余 15 盘在查询时均已完赛，因此单个窗口允许双向注意力。每个 batch 元素是独立窗口，不在不同样本之间做注意力。若将来改成一条长序列同时预测多个位置，必须重新设计因果掩码和标签移位，不能沿用此实现。

**标准化**　只使用开发训练集所有目标视角第 16 个位置的四个连续字段统计均值和总体标准差。给历史和查询 token 的相同字段共用这套变换。第 2–4 列 one-hot 不变。标准差小于 10⁻⁶ 时分母取 1。四组都先在共同的未加权训练池上拟合相同的无监督缩放，门槛组只限制梯度样本。因此门槛组是“仅高分视角产生训练损失”的实验。最终重训只在 2025 年核心池重新拟合。所有验证、测试数据只调用已存储的变换。

**标签**　`y` 为形状 [B] 的 int64 类别索引。训练时把未经过 Softmax 的三个 logits 交给 `cross_entropy`。推理时对最后一维做 Softmax。交叉熵已完成对数概率计算，不要先做 Softmax 再交给交叉熵。

### 2.2 四组只改变训练样本权重

R 代表**目标开局时该视角棋手本人的原始 Blitz 等级分**，单位为分。绝不能误用对手等级分、Elo Mean、标准化后的数值或本局结束分。

| 卡 | 标识 | 原始权重 w(R) | 有效训练池 |
|---|---|---|---|
| 0 | `uniform` | 1 | 全部 |
| 1 | `linear` | R / 2000 | 全部 |
| 2 | `exp` | 2^((R − 2000) / 500) | 全部，每增加 500 分权重翻倍 |
| 3 | `cut2300` | R ≥ 2300 时取 1，其余取 0 | 仅目标本人达到 2300 的视角 |

| 本人赛前分 | 无权重 | 线性 | 指数 | 门槛 |
|---:|---:|---:|---:|---:|
| 1000 | 1 | 0.50 | 0.25 | 0 |
| 1500 | 1 | 0.75 | 0.50 | 0 |
| 2000 | 1 | 1.00 | 1.00 | 0 |
| 2299 | 1 | 1.1495 | 1.5136 | 0 |
| 2300 | 1 | 1.15 | 1.5157 | 1 |
| 2500 | 1 | 1.25 | 2.00 | 1 |
| 3000 | 1 | 1.50 | 4.00 | 1 |
| 3500 | 1 | 1.75 | 8.00 | 1 |

例如同一盘 2500 对 2000，均分只有 2250。门槛组保留 2500 棋手的视角，跳过 2000 棋手的视角。这盘在双方将来的历史中都保留。另三组两条视角均可用，按各自权重计算损失。

**完整训练池的目标**

$$
L=\frac{\sum_i w_i\,[-\log p_i(y_i)]}{\sum_i w_i}
$$

实际实现只对正权重视角等概率洗牌。设 A 是正权重集合，先在整个 A 上计算平均权重，再用下式计算小批量损失。

$$
\bar w_A=\frac{1}{|A|}\sum_{i\in A} w_i,\qquad
L_B=\frac{1}{|B|}\sum_{i\in B}\frac{w_i}{\bar w_A}[-\log p_i(y_i)]
$$

这样一个完整的无重复遍历对应全局加权目标，批次尺度也比较稳定。不要同时按 w 采样又按 w 加权。不要把玩家权重传给 PyTorch 的类别权重参数，后者按 W/D/L 三个类别处理。门槛组只从有效下标抽取，避免零权重批次。

**手算校验**　一批只有两名棋手，分数为 2000 和 2500。模型给真实类别的概率分别是 0.60 和 0.30。若这两条恰为整个训练池，二者原始损失约 0.510826、1.203973。无权重损失约 0.857399，线性约 0.895907，指数约 0.972924，门槛组约 1.203973。实现与手算误差应小于 10⁻⁵。

**加权后实际由谁贡献损失**　对每个分段报告 `该段 sum(w) / 全部 sum(w)`，再计算权重有效样本量。

$$
N_{\mathrm{eff}}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}
$$

这是权重集中度诊断。它没有消除同一人反复出现、两方共享结果、窗口重叠的相关性。另报唯一账号数、账号最大权重占比、权重最高 1% 账号的占比。发现过度集中时保留原四组，另立后续敏感性实验，不能事后更改指数或删掉极端样本再沿用旧实验名。

### 2.3 训练预算与公平比较

| 超参数 | 首版默认 |
|---|---|
| 训练精度 | FP32，先把最小复核链路跑通。V100 上如需 FP16，四组统一另开实验，检查溢出 |
| 优化器 | AdamW，学习率 0.0003，weight decay 0.01，betas (0.9,0.999)，eps 10⁻⁸ |
| 学习率计划 | 常数，无 warmup，不按组调学习率 |
| Batch | 每个独立模型 1024 条视角。四张卡各训练一个模型 |
| 梯度 | 梯度范数上限 1.0。出现非有限值立即停止并记录批次 |
| 初始化 | 种子 42。四个 `meta.json` 的初始权重 SHA-256 必须一致 |
| 可重复性 | 每组使用独立但同种子的随机序列，启用确定性运算，保存软硬件版本 |
| 标准预算 | B 为批量，N 为共享开发训练视角数，最多 20 × ceil(N/B) 次参数更新 |
| 检查频率 | 所有组每 ceil(N_high/B) 步验证一次，最后一步也验证 |
| 早停 | 若 3 × ceil(本组有效视角数/B) 个更新步未改善，在下一个检查点停止。改善门槛为 10⁻⁶ |
| 模型选择 | 依据 2025 年验证 TT 的单方主 Log Loss，保留最优检查点。分数近似相同取更早的检查点 |

**为什么要同时记录步数和遍历次数。** 假设训练池有 200 万条视角，其中 2300+ 只有 10 万条。相同 1000 个更新步、每步 1024 条，对全部样本约是 0.512 遍，对门槛组约是 10.24 遍。因此不能只写“都训练 20 epoch”。本方案采用共同最大更新预算、共同验证步点，允许各自在相同的有效遍历耐心下早停。

报告中保留下面两类对照。

1. **相同计算量。** 取所有组都有日志的最大共同检查步数，比较该步的验证 Log Loss。使用各自的 `log.jsonl` 交集。若打算在测试集同时评价该步，训练前就须另存该步模型，本参考代码只留最佳模型。
2. **各自最佳。** 报告四组按相同验证指标选出的最佳检查点、更新步数、有效遍历次数和样本数。主结论采用这组预先定义的选择规则。

额外建议做一个“只看当前四字段”的基线，区分加权收益与历史信息收益。可在完整四组跑完后，另用同一批可评分视角拟合多项逻辑回归，输入本人分差、均分、基础秒数、加秒数。不能用高分者必胜的硬标签直接计算 Log Loss。基线属于附加实验，四卡首轮不用改变。

### 2.4 四卡启动前

**本机须按 GPU UUID 选卡。** `nvidia-smi` 的编号与 CUDA 默认编号顺序不同；不要把数字编号传给 `CUDA_VISIBLE_DEVICES`。先筛出四张 V100，再限制进程只看这些 UUID，核对名称后才做 GPU 运算。

```bash
source "$HOME/game_predictor/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
sha256sum -c reports/dev.sha256
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv > reports/gpu.txt
mapfile -t v100s < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
[[ "${#v100s[@]}" -eq 4 ]] || { echo "Expected four V100s; stop" >&2; exit 1; }
visible="$(IFS=,; echo "${v100s[*]}")"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$visible" python - <<'PY'
import torch
names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(torch.__version__, torch.version.cuda, names)
assert len(names)==4 and all("V100" in n for n in names)
for i in range(4):
    x = torch.ones(8,8,device=f"cuda:{i}")
    print(i,names[i],torch.cuda.get_device_capability(i),(x@x)[0,0].item())
PY
```

先用小快照做一次 1 个预算轮次的真实 GPU 验证，单独使用 `runs/preflight` 路径，并查看损失、GPU 利用率和数据读取耗时。若发生显存不足，统一降为 512 或 256，再从相同初始化重启四组。若高分样本太少，检查 `N_high` 和训练文件，不得默默关闭门槛。

### 2.5 四张卡同时训练

使用项目根目录的 `run_dev.sh`。需要 Bash。脚本按 UUID 筛选四张 Tesla V100，并在启动训练前检查可见设备名称；每个进程只看到一张卡，进程内部使用 `cuda:0`。不要改成数字编号循环。无需 DDP、DataParallel 或梯度同步。一个模型的有效 batch 仍是 1024。

```bash
bash run_dev.sh 42
```

用以下命令检查训练日志和初始化指纹。

```bash
tail -n 3 logs/dev_42_*.log
python - <<'PY'
from pathlib import Path
import json
base=Path("runs/dev_42")
metas=[json.loads(p.read_text()) for p in sorted(base.glob("*/meta.json"))]
assert len(metas)==4
assert len({m["init"] for m in metas})==1
assert len({str((m["mu"],m["sd"],m["N"],m["batch"])) for m in metas})==1
common=None
for m in metas:
    d=base/m["mode"]
    assert (d/"model.pt").exists()
    rows=[json.loads(z) for z in (d/"log.jsonl").read_text().splitlines()]
    points={x["step"] for x in rows}
    common=points if common is None else common & points
    print(m["mode"], m["active"], m["ESS"], (d/"choice.json").read_text())
assert common
print("last shared step",max(common))
PY
```

- `meta.json` 记录初始化指纹、参数量、标准化统计量、有效样本量和配置。
- `log.jsonl` 记录更新步、区间训练损失、验证 Log Loss、有效遍历次数。
- `model.pt` 保存所选权重和缩放参数，`choice.json` 保存对应的验证步数。用临时文件原子替换检查点。
- 参考实现没有自动恢复优化器状态。意外中断后，将旧输出目录改名保留，用原始配置和种子从头重跑该组。不要把仅有推理权重的文件当作完整训练状态。
- 若调度器改变了设备可见性，先重新核对 UUID 与设备名称；无法确认四张 V100 时停止启动训练。

### 2.6 冻结验证结果，再做全年重训

对四个最佳开发模型各做一次验证输出。先算主指标，再分析双方融合和分歧。

```bash
mapfile -t v100s < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
[[ "${#v100s[@]}" -eq 4 ]] || { echo "Expected four V100s; stop" >&2; exit 1; }
modes=(uniform linear exp cut2300)
for slot in 0 1 2 3; do
    mode="${modes[$slot]}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${v100s[0]}" \
      python -m test.score "runs/dev_42/$mode/model.pt" packs/ttdev/valid.bin \
        "reports/dev_42_$mode" --device cuda:0
done
```

正式报告宜复跑 `bash run_dev.sh 43` 和 `bash run_dev.sh 44`，每个种子仍四卡并行。若只跑一个种子，注明“单次初始化”。不要从多次相近实验中只挑最好的一个种子。四种策略均可进入最终同场比较，若要选单一推荐策略，应在接触 2026 成绩前按跨种子平均验证 Log Loss 锁定。

**可执行的全年重训规则**　冻结模型结构、特征、权重、已知开发赛事清单、主指标、融合方式和各组最佳有效遍历次数。以下将核心池 1–10 月和 11–12 月视角合并。不得额外拼入 TT 专用验证快照。两段区间交界时仍采用开发时的保守排除口径，极少数跨切点未完赛目标不重放为训练标签。

```bash
set -euo pipefail
test ! -e packs/full2025.bin
cat packs/core/train.bin packs/core/blitz.bin > packs/full2025.bin
python -m data_processing.audit packs/full2025.bin > reports/full2025-audit.txt
sha256sum packs/full2025.bin > reports/full2025.sha256
```

每个模型用相同种子从头训练，统一在完整 2025 核心池重算标准化。最终步骤按 `ceil(开发最佳步数 × 全年本组有效视角数 / 开发本组有效视角数)` 预先换算，保持相近数据遍历比例。下面整段可保存为 `run_final.sh`，用 `bash run_final.sh 42` 运行。重训程序没有验证或测试输入。

```bash
#!/usr/bin/env bash
set -euo pipefail
source "$HOME/game_predictor/miniconda3/etc/profile.d/conda.sh"
conda activate predictor
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
seed="${1:-42}"
export SEED="$seed"
base="runs/final_${seed}"
mkdir "$base"
python - <<'PY' > "$base/budget.txt"
import json,math,os
from pathlib import Path
from data_processing.pack import readbin
data=readbin("packs/full2025.bin")
for i,mode in enumerate(("uniform","linear","exp","cut2300")):
    d=Path("runs")/("dev_"+os.environ["SEED"])/mode
    meta=json.loads((d/"meta.json").read_text())
    best=json.loads((d/"choice.json").read_text())
    n=int((data["r"]>=2300).sum()) if mode=="cut2300" else len(data)
    print(i,mode,math.ceil(best["step"]*n/meta["active"]),meta["batch"])
PY
mapfile -t gpus < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
if [[ "${#gpus[@]}" -ne 4 ]]; then
    echo "Expected exactly four Tesla V100 GPUs; refusing to train" >&2
    exit 1
fi
visible="$(IFS=,; echo "${gpus[*]}")"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$visible" \
  python -c 'import torch; names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]; print(names); assert len(names)==4 and all("V100" in n for n in names)'
pids=()
while read -r slot mode steps batch
do
    gpu="${gpus[$slot]}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" python -u -m train.fit "$mode" packs/full2025.bin \
      "$base/$mode" --seed "$seed" --device cuda:0 --batch "$batch" \
      --refit-steps "$steps" > "logs/final_${seed}_${mode}.log" 2>&1 &
    pids+=("$!")
done < "$base/budget.txt"
rc=0
for pid in "${pids[@]}"
do
    wait "$pid" || rc=1
done
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
sha256sum "$base"/*/model.pt > "$base/frozen.sha256"
```

若最佳有效遍历次数小于 1，全年数据均进入候选训练池，但单次重训不保证每条记录都被访问。保留实际遍历比例，不能宣称看完全部样本。若项目改用“年度池至少完整遍历一次”的规则，须在查看测试结果前统一设定。

<a id="testing"></a>

## 3. 在 2026 TT 上冻结回放和评分

### 3.1 先锁清单，后读结果

由评估人员只按日期、官方赛事身份、完赛状态及此前是否已被用于开发来确定 `test` 与 `seen`，提前记录数据截止时间。不要根据结果、某届明星出席率、双方分差或胜负比例挑赛事。

沿用 1.9 的两类输入。`inputs/test_people.csv` 是所选场次的公开参赛账号并集，`inputs/test_sources.csv` 含 `slug,eid,split,expected_games,verified_ids`。测试包只包含 2026 TT 的目标局。为了还原每一局开局前的 15 盘，必须同时取得这批人更早的普通 Blitz。模型不会拿到测试账号 ID 或 TT 标识，训练时也不会回读该清单。

```bash
set -euo pipefail
sha256sum -c runs/final_42/frozen.sha256
python -m data_processing.collect inputs/test_people.csv raw/test --limit 1000000 --lo 2024-01 --hi 2027-01 | tee logs/test-download.log
python -m data_processing.index_games raw/test indexes/test.sqlite
python -m data_processing.events indexes/test.sqlite inputs/test_sources.csv inputs/test_events.csv
python -m data_processing.pack indexes/test.sqlite packs/tt2026 --pre inputs/pre-test.csv --events inputs/test_events.csv
python -m data_processing.audit packs/full2025.bin packs/tt2026/test.bin > reports/test-audit.txt
sha256sum inputs/test_events.csv packs/tt2026/test.bin > reports/test.sha256
mapfile -t v100s < <(
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
      awk -F, '$2 ~ /Tesla V100-PCIE-16GB/ {gsub(/[[:space:]]/, "", $1); print $1}'
)
[[ "${#v100s[@]}" -eq 4 ]] || { echo "Expected four V100s; stop" >&2; exit 1; }
modes=(uniform linear exp cut2300)
for slot in 0 1 2 3; do
    mode="${modes[$slot]}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${v100s[0]}" \
      python -m test.score "runs/final_42/$mode/model.pt" packs/tt2026/test.bin \
        "reports/test_42_$mode" --device cuda:0
done
```

测试档案的上界只是允许范围。实际只访问已列出的月份，清单中只能放入截止时间前已结束的完整赛事。如果 `seen.bin` 非空，使用相同命令和独立输出路径另算，永远不要把它拼进主测试文件。若有多种子，仍按冻结方案对每个种子运行相同评估。

**允许**　1 月比赛完赛并公开之后，其结果可用作 2 月开局前的历史。某届 TT 第一轮完赛后，同样可用于第二轮。所有输入都是“截至该盘开局时已知”的快照。

**禁止**　用后轮结果、赛后更新的当前评级、最终积分、当局 PGN 走法、2026 总体胜率、2026 统计量更新网络或标准化。不能因测试中发现某组效果差而换指数、换分数门槛或更换赛事。

### 3.2 主指标与概率评价

每个可评分视角输出 `[P(W),P(D),P(L)]`。检查三者均有限、非负，总和与 1 的误差不超过 10⁻⁶。结果必须能定位到原始 game_id 和视角。预测时启用 `model.eval()` 和无梯度模式。完整概率先落盘，最后才做 argmax。

**主指标为先算各视角、再按对局等权平均的未加权 Log Loss。** 一盘两条视角不会比一盘一条视角有双倍影响。所有模型都使用同一份测试记录，包括低于 2300 的目标视角。门槛只用于训练。

设第 g 局拥有可用视角集合 V_g，pᵥ 是视角 v 对真实标签 yᵥ 的估计，G 是至少有一个视角的独立对局数。使用自然对数。

$$
LL = \frac{1}{G}\sum_g\frac{1}{|V_g|}
\sum_{v\in V_g}-\ln\bigl(\max(p_v(y_v),10^{-15})\bigr)
$$

- **Brier Score** 用三个类别的平方误差之和，范围 0–2。对每个视角先算三项之和，再按同一方式在局内、局间平均，不再除以 3。
- **Accuracy** 取最大概率对应的类别与实际结果比较，同样先按局内平均。报告概率恰好相等时的固定选择顺序。参考程序在白方方向按 W、D、L 顺序处理并列。
- **按届平均** 对每届先求均值，再对赛事等权平均。与上面的按局平均并列报告，不能混用。
- **校准** 对实际对外输出的白胜、和、黑胜概率分别做 10 个宽度 0.1 的箱。每箱记录样本量、平均预测、实际频率和二者差。最后一箱包含 1。单视角校准时每个视角乘以该局视角数的倒数。准确率低的和棋类别仍需看概率校准。
- **手算检查** 若本人预测为 [0.45,0.20,0.35]，实际本人负，Log Loss 约为 1.049822，Brier Score 为 0.665，Accuracy 为 0。均匀三类基准的 Log Loss 为 ln(3) ≈ 1.098612，Brier Score 为 2/3。仅供程序核对。

### 3.3 把两方结果转换为真正的单盘预测

假设白方输入得出 `pW_self = [0.60,0.12,0.28]`，黑方输入得出 `pB_self = [0.50,0.18,0.32]`。先把黑方的 W 与 L 互换，D 保持不变。

| 来源 | 白胜 | 和棋 | 黑胜 |
|---|---:|---:|---:|
| 白方历史 | 0.60 | 0.12 | 0.28 |
| 黑方历史，已翻转 | 0.32 | 0.18 | 0.50 |
| 两边概率平均 | 0.46 | 0.15 | 0.39 |

双视角局采用两边概率的算术平均。单视角局用唯一的白方方向概率。零视角局不通过补零、复制其他人或删母表掩盖，标为未覆盖。若业务必须输出每一盘，额外冻结一个仅使用当前赛前分与时控的模型作缺失回退，并单列“含回退”的成绩。本参考程序只统计有窗口的局。

**不要把融合后的分数直接当作主模型进步。** 先算两方损失的均值，与先平均概率再算损失，一般会不同。对数损失的凸性保证，平均概率后的损失不大于两边损失的平均值。比较融合价值时，在相同双视角子集分别列出白方单侧、黑方单侧、融合以及当前分基线。

**双方分歧度**　只对双视角计算总变差距离。两个向量必须先转到相同方向。

$$
TV=\tfrac12\sum_{k\in\{W,D,L\}}|p_k^{white}-p_k^{black\rightarrow white}|
$$

上例 TV = 0.28。预先固定分箱 [0,0.1)、[0.1,0.2)、[0.2,0.3)、[0.3,1]，每箱报告局数、实际和棋率、预测和棋率和融合损失。分歧度与冷门的相关性属于探索性结果。两次推理共享对局条件，不能假定条件独立，也不要直接相乘。

### 3.4 覆盖率、校准和配对比较的复核命令

`score.py` 写出白方方向的 `views.parquet`、每局一行的 `games.parquet`、按届的 `events.csv` 和 `summary.json`。在逐局表中，`ll/brier/acc` 是先算各视角指标再求局内平均。`pW/pD/pL` 是已融合的白方方向概率，`fused_*` 才是它们的指标。单视角局的 `tv` 为空。

下列命令检查四份输出使用相同目标与标签，计算覆盖率、融合概率的校准表、相对无权重组的成对损失差。抽样单位为整届赛事，每次保留该届全部对局。同一批重抽的赛事同时用于两个模型。

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd
modes=["uniform","linear","exp","cut2300"]
raw=pd.read_csv("inputs/test_events.csv")
raw=raw[raw.split=="test"].set_index("g").sort_index()
assert raw.index.is_unique and len(raw)>0
tables={}
for mode in modes:
    d=Path("reports/test_42_"+mode)
    z=pd.read_parquet(d/"games.parquet").set_index("g").sort_index()
    assert z.index.is_unique and z.index.isin(raw.index).all()
    assert np.array_equal(z.eid.values,raw.loc[z.index,"eid"].values)
    if tables:
        ref=tables["uniform"]
        assert z[["eid","views","y_white","t"]].equals(ref[["eid","views","y_white","t"]])
    tables[mode]=z
    cov=raw[["eid"]].join(z[["views"]]).fillna({"views":0})
    pd.crosstab(cov.eid,cov.views).reindex(columns=[0,1,2],fill_value=0).to_csv(d/"coverage.csv")
    print(mode,"coverage",len(z)/len(raw),"LL",z.ll.mean(),"paired games",(z.views==2).sum())
    rows=[]
    for k,col in enumerate(["pW","pD","pL"]):
        bins=np.minimum(9,np.floor(z[col]*10).astype(int))
        for j in range(10):
            s=z[bins==j]
            obs=(s.y_white==k).mean()
            rows.append((col,j,len(s),s[col].mean(),obs,s[col].mean()-obs))
    pd.DataFrame(rows,columns=["class","bin","n","forecast","observed","gap"]).to_csv(d/"calibration.csv",index=False)
for mode in modes[1:]:
    z=tables[mode]
    diff=z.ll-tables["uniform"].ll
    v=diff.groupby(z.eid).agg(["sum","count"]).to_numpy()
    if len(v)<2:
        print(mode,"single event, descriptive comparison only")
        continue
    rng=np.random.default_rng(42)
    draws=rng.integers(0,len(v),size=(2000,len(v)))
    sums=v[draws].sum(1)
    ci=np.quantile(sums[:,0]/sums[:,1],[.025,.975])
    print(mode,"delta LL",diff.mean(),"event bootstrap 95% interval",ci)
PY
```

负的 ΔLL 表示相对无权重组改善。区间跨零时避免下“稳定胜出”的结论。不同周有重复棋手，按赛事重抽也不能消除所有相关性。可进一步按相邻周做分块重抽。若有 3 个种子，先报告每种子指标，再报告平均及标准差。不能把不同种子下的同一盘当成新的独立比赛。

建议把 2026 各届、5+0、不同绝对分差、本人赛前分低于/达到 2300、双方视角齐备与否、训练期未出现的棋手分别列成附表。分组字段只用于解释表现。样本很少的子组要同时公布实际数量。

### 3.5 结果表模板

| 训练策略 | 有效视角数 | 权重 ESS | 最佳更新步 | 等效遍历 | 验证 LL | 测试主 LL | 测试 Brier | Accuracy | 融合 LL | ΔLL 对无权重 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 0 |
| Linear | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Exponential | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Player ≥2300 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

表旁列出预先冻结的主要比较、TT 届数、实际完整局数、覆盖率、双视角率、数据截止时间和使用的随机种子。验证分来自开发模型，测试分来自全年重训模型。不要用训练阶段加权损失直接排名。

<a id="release"></a>

## 4. 交付、排错与复现

### 4.1 遇到异常时从哪里查

| 现象 | 先检查 | 处理动作 |
|---|---|---|
| 旧赛事接口 404、人数明显偏少 | slug、比赛状态、排名页是否完整 | 换完整历史名单，用本地 CSV。保留未解决场次 |
| 档案有比赛，打包却接近 0 条 | `gaps`、`bad`、`no_pre`、开始时间和改名 | 先查 3 个账号和原始头部，确认关键字段后重建，禁止把空档当作无棋 |
| 跳过 2300 以下的历史，分数突然变好 | 是否在滑窗前删行 | 用共同全量序列重建，门槛只在训练下标上执行 |
| 赛前预测高得异常 | 双方等级分是否含本局更新、查询结果列、跨集重复、是否误读终局 | 暂停报告成绩，以原始时间线回放，修复后四组一起重跑 |
| 线性与指数结果完全相同 | 是否使用相同权重、误用类别权重、把权重归一为 1 | 核对第 2.2 节手算和 `ESS`，检查逐条交叉熵维度 |
| 训练损失下降，门槛组很快过拟合 | 高分账号数、最大账号占比、实际遍历次数 | 保留早停记录，在报告中披露。扩容时按预先确定的候选顺序追加 |
| 双方都认为自己赢，融合和棋不对 | 黑方 W 与 L 是否互换。D 是否被错误替换成 0.5 | 使用第 3.3 节的数值例子做单元测试 |
| 四个模型的可评分局数不同 | 训练门槛是否错误地传给测试加载器 | 使用相同只读 `test.bin`，一致性检查通过后再比较 |
| 数据目录已经存在或进程中断 | 检查点和快照是否已冻结 | 保留失败目录，换新版本目录重跑。不要手工混合不同版本的二进制文件 |

### 4.2 交付清单

- [ ] 记录 2024 候选来源、种子、档案起止、不可解析账号、失败月份、扩容批次和独立棋手数。
- [ ] 冻结并保存训练/验证/测试对局清单、原始快照哈希、等级分与时钟证据、排除表、所有输入文件哈希。
- [ ] 记录 500 人试抓及最终 G_raw、G_usable、N、N_high、实际训练数据范围、历史覆盖率和 TT 母表分母。
- [ ] 保存四组模型、初始化匹配记录、实际训练步数、有效遍历次数、早停依据、每个种子的结果，验证后冻结测试方案。
- [ ] 报告单侧与融合两套输出、逐场评分、校准、区间、不确定性与已探索场次。对外发布时遵守数据提供方条款，优先只交付可复现代码、清单标识和必要汇总。
- [ ] 如果只有合成数据自测，明确写清。没有完成真实抓取和测试前，表格不得填入猜测的准确率或增益。

**验收分层**　离线自测只验证程序逻辑。真实试抓通过还需要检验来源、时区、赛前分、覆盖率和连续性。正式运行通过再要求四组同输入、可复现配置、验证阶段冻结和样本外评分。任何一层均不能代替下一层。

<a id="sources"></a>

## 5. 可核查的原始资料

1. [Chess.com Published-Data API](https://www.chess.com/news/view/published-data-api) 与 [PubAPI 帮助中心](https://support.chess.com/en/articles/9650547-what-is-the-pubapi-and-how-do-i-use-it) 提供账号、月份、响应状态、API 使用方式及字段说明。实施前复查 Complete Monthly Archives、Rate Limiting 和 Tournament 三节。
2. [TT 时控变更公告](https://www.chess.com/news/view/new-titled-tuesday-format-esports-world-cup-taketaketake) 与 [TT 赛事介绍](https://www.chess.com/article/view/titled-tuesday) 说明赛制和 5+0 的切换时间。
3. 试抓参考赛事包括 [2024-12-17 Early TT](https://www.chess.com/tournament/live/early-titled-tuesday-blitz-december-17-2024-5287647)、[2024-12-04 Arena Kings](https://www.chess.com/tournament/live/arena/arena-kings-3826681)、[2024-12-23 5+0](https://www.chess.com/tournament/live/arena/50-blitz-3898581)、[2024-12-31 3+0](https://www.chess.com/tournament/live/arena/30-blitz-3907989)。[历史 TT 项目](https://github.com/cmgchess/Titled-Tuesday-Data) 是第三方整理的辅助清单，须对照官方赛事核验。
4. [PyTorch 历史版本安装](https://pytorch.org/get-started/previous-versions/)、[TransformerEncoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html)、[CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)、[可重复性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html) 可用于核查环境和实现。不同驱动、软件版本和硬件间不能保证逐位一致。
5. [Match Prediction Using Learned History Embeddings](https://openreview.net/pdf?id=d2XZsOT-_U_) 为公开投稿稿件，研究历史比赛向量与赛前结果预测，和棋按半分处理。[Rosenthal 2025](https://hdsr.mitpress.mit.edu/pub/ex6vbavk/release/2) 讨论等级分、和棋概率和超额得分。这些工作提供背景，本文四组加权、样本预算和模型参数是本项目自己的实验设计。

<a id="code"></a>

## 附录 A　可直接提取的十个 Python 程序

使用第 1.1 节命令提取到同一目录。保留每个代码块前的文件名标记。程序依赖本地可信输入文件，不需要网站账号密码。请在未改动的原始 Markdown 上执行提取器，富文本编辑器可能过滤注释。

**交付前实测范围**　附录已在 Python 3.12、PyTorch 2.7.1 CPU 环境用合成数据检查了档案索引、缺月断窗、四种权重、同初始值、模型保存和回读、单侧与融合评分。额外用模拟的月档案响应检查本地缓存、独立赛前分联结和全年重训。未对真实赛事进行批量下载、等级分认证、四卡运行或 500 万盘规模压测。

| 程序 | 作用 |
|---|---|
| `collect.py`、`roster.py` | 公共接口串行访问、核对名单、记录月档案快照 |
| `index_games.py`、`diagnose.py` | 清洗索引、冲突标记、评级时点的辅助诊断 |
| `events.py`、`pack.py` | TT 母表与事件清单、15 盘窗口、严格时序与打包 |
| `audit.py` | 分布、有效样本量与不同目标文件间的重复局检查 |
| `fit.py`、`score.py` | 四组共用模型、训练、重训、检验、单方和双侧输出 |
| `smoke.py` | 不联网的合成数据测试 |


### A.1　collect.py

<!-- script: collect.py -->
```python
"""Serial PubAPI reader. Inputs are public event identifiers or verified usernames."""
import argparse, csv, gzip, hashlib, json, os, random, re, time
from pathlib import Path
from urllib.parse import quote, urlparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import requests

API = "https://api.chess.com/pub/"
def digest(b):
    return hashlib.sha256(b).hexdigest()

def atomic(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part")
    q.write_bytes(b)
    q.replace(p)

def get(path):
    contact = os.environ.get("CHESS_CONTACT", "").strip()
    agent = "BlitzWDL/1.0" + (" (" + contact + ")" if contact else "")
    headers = {"User-Agent": agent}
    for i in range(6):
        time.sleep(0.4)
        delay = 2**i + random.random()
        try:
            r = requests.get(API + path, headers=headers, timeout=(10, 60))
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                raise SystemExit(f"HTTP {r.status_code}: stop and check access")
            if r.status_code == 429:
                retry = r.headers.get("Retry-After", "60")
                try:
                    wait = int(retry)
                except ValueError:
                    wait = parsedate_to_datetime(retry).timestamp() - time.time()
                delay = max(60, delay, wait)
                if i == 5:
                    raise SystemExit("429 persists, stop this reader")
            elif r.status_code < 500:
                raise ValueError(f"{path} HTTP {r.status_code}")
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.JSONDecodeError):
            pass
        time.sleep(delay)
    raise ValueError(f"{path}: retries exhausted")

def fetch_months(row, root, lo, hi):
    name = row["username"].strip().lower()
    info = get("player/" + quote(name, safe=""))
    pid = int(info["player_id"])
    if row.get("player_id") and int(row["player_id"]) != pid:
        raise ValueError("identity mismatch " + name)
    canonical = info["username"].lower()
    prefix = "player/" + quote(canonical, safe="") + "/games/"
    links = get(prefix + "archives")["archives"]
    if not isinstance(links, list):
        raise ValueError("bad archive index")
    avail = set()
    for link in links:
        found = re.search(r"/games/(\d{4})/(\d{2})/?$", urlparse(link).path)
        if not found:
            raise ValueError("unexpected archive URL")
        ym = "-".join(found.groups())
        if lo <= ym < hi:
            avail.add(ym)
    home = root / str(pid)
    marker = home / "index.json"
    old = json.loads(marker.read_text()) if marker.exists() else {}
    if old and (old["lo"],old["hi"],old["pid"]) != (lo,hi,pid):
        raise ValueError("new date range needs a new snapshot directory")
    months = {}
    for ym in sorted(avail):
        p = home / (ym + ".json.gz")
        prior = old.get("months", {}).get(ym, {})
        if p.exists() and digest(p.read_bytes()) == prior.get("sha256"):
            months[ym] = prior
            continue
        try:
            doc = get(prefix + ym.replace("-", "/"))
            if not isinstance(doc.get("games"), list):
                raise ValueError("missing games array")
            b = gzip.compress(json.dumps(doc, separators=(",",":")).encode(), mtime=0)
            atomic(p, b)
            months[ym] = {"sha256": digest(b), "games": len(doc["games"])}
        except (ValueError, KeyError) as e:
            months[ym] = {"error": str(e)}
    record = dict(pid=pid, username=canonical, alias=name, lo=lo, hi=hi, months=months,
                  retrieved=datetime.now(timezone.utc).isoformat())
    atomic(marker, json.dumps(record, indent=2).encode())
    return pid, sum("error" in x for x in months.values())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("roster")
    p.add_argument("root", type=Path)
    p.add_argument("--lo", default="2024-01")
    p.add_argument("--hi", default="2026-01")
    p.add_argument("--limit", type=int, default=500)
    a = p.parse_args()
    if a.lo >= a.hi or a.limit < 1:
        p.error("check dates or limit")
    rows = {}
    with open(a.roster, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            u = r["username"].strip().lower()
            if not u or any(c.isspace() for c in u):
                raise ValueError("bad username")
            if u in rows and rows[u].get("player_id") != r.get("player_id"):
                raise ValueError("conflicting ids")
            rows[u] = r
    ids = set()
    for u in sorted(rows, key=lambda x: digest(("42|" + x).encode()))[:a.limit]:
        try:
            pid, failed = fetch_months(rows[u], a.root, a.lo, a.hi)
            print(u, pid, "duplicate" if pid in ids else "indexed", "gaps", failed, flush=True)
            ids.add(pid)
        except (ValueError, KeyError) as e:
            print("UNRESOLVED", u, e, flush=True)
    print("distinct indexed players",len(ids))

if __name__ == "__main__":
    main()
```

### A.2　roster.py

<!-- script: roster.py -->
```python
"""Build a verified roster from tournament and round endpoints."""
import csv,json,re,sys
from pathlib import Path
from urllib.parse import urlsplit
from data_processing.collect import get,atomic,digest

def participant_names(rows,label):
    if not isinstance(rows,list):
        raise ValueError(("missing participant list",label))
    names = {r["username"].strip().lower() for r in rows}
    if "" in names or len(names)!=len(rows):
        raise ValueError(("empty or duplicate participant",label))
    return names

def complete_roster(event,folder,slug):
    names = participant_names(event.get("players"),slug)
    rounds = event.get("rounds",[])
    if not isinstance(rounds,list):
        raise ValueError(("bad round list",slug))
    expected_rounds = event.get("settings",{}).get("total_rounds")
    if expected_rounds is not None and len(rounds)!=int(expected_rounds):
        raise ValueError(("round count mismatch",slug,len(rounds),expected_rounds))
    round_dir = folder/(slug+"_rounds")
    for number,link in enumerate(rounds,1):
        parsed = urlsplit(link)
        prefix = "/pub/tournament/"+slug+"/"
        if parsed.hostname != "api.chess.com" or not parsed.path.startswith(prefix):
            raise ValueError(("unexpected round URL",slug,link))
        endpoint = parsed.path.removeprefix("/pub/")
        cache = round_dir/(f"{number:02d}.json")
        if not cache.exists():
            atomic(cache,json.dumps(get(endpoint)).encode())
        detail = json.loads(cache.read_text())
        names.update(participant_names(detail.get("players"),endpoint))
    return names

def build(src,folder,out):
    if out.exists():
        raise FileExistsError(out)
    people = {}
    with open(src,encoding="utf-8-sig") as f:
        for ev in csv.DictReader(f):
            slug = ev["slug"]
            if not re.fullmatch("[a-zA-Z0-9_-]+",slug):
                raise ValueError("unsafe or invalid slug")
            alt,cache = folder/(slug+".csv"),folder/(slug+".json")
            if alt.exists():
                with alt.open(encoding="utf-8-sig") as ff:
                    part = list(csv.DictReader(ff))
                names = participant_names(part,"fallback "+slug)
            else:
                if not cache.exists():
                    atomic(cache,json.dumps(get("tournament/"+slug)).encode())
                names = complete_roster(json.loads(cache.read_text()),folder,slug)
            if len(names)!=int(ev["expected"]):
                raise ValueError(("check roster",slug,len(names),ev["expected"]))
            for name in names:
                people.setdefault(name,set()).add(ev["source"])
    if not people:
        raise ValueError("no participants")
    with open(out,"x",newline="") as f:
        w = csv.writer(f)
        w.writerow(["username","sources"])
        for u in sorted(people,key=lambda x:digest(("42|"+x).encode())):
            w.writerow([u,"+".join(sorted(people[u]))])
    print("usernames",len(people))

if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
```

### A.3　index_games.py

<!-- script: index_games.py -->
```python
"""Turn frozen account-month snapshots into an auditable SQLite index."""
import argparse, calendar, csv, gzip, json, re, sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from collect import digest

UTC = timezone.utc
DRAW = {"agreed","stalemate","repetition","insufficient","50move","timevsinsufficient"}
LOSS = {"checkmated","timeout","resigned","lose","abandoned"}

def stamp(ym):
    return calendar.timegm(datetime.strptime(ym,"%Y-%m").timetuple())

def header(pgn):
    tags = {}
    for line in pgn.lstrip().splitlines():
        if not line.startswith("["):
            break
        m = re.fullmatch(r'\[(\w+)\s+"(.*)"\]\s*', line)
        if m:
            tags[m[1]] = m[2]
    return tags

def result(w,b):
    if w == "win" and b in LOSS:
        return 0
    if w in DRAW and b in DRAW:
        return 1
    if b == "win" and w in LOSS:
        return 2
    return -1

def parse(g, aliases):
    end = int(g["end_time"])
    m = re.search(r"/(?:game/live|live/game)/(\d+)/?$",urlsplit(g["url"]).path)
    if m is None:
        raise ValueError("unknown id")
    gid = int(m.group(1))
    w,b = g["white"],g["black"]
    wn,bn = w["username"].lower(),b["username"].lower()
    if int(wn in aliases) + int(bn in aliases) != 1:
        raise ValueError("ambiguous side")
    side = int(bn in aliases)
    h = header(g.get("pgn") or "")
    issues = []
    try:
        dt = h["UTCDate"] + " " + h["UTCTime"]
        start = calendar.timegm(datetime.strptime(dt, "%Y.%m.%d %H:%M:%S").timetuple())
        if not 0 < start < end:
            raise ValueError()
    except (KeyError,ValueError,OverflowError):
        start = 0
        issues.append("clock")
    y = result(w.get("result"),b.get("result"))
    if y < 0 or h.get("Result") != ("1-0","1/2-1/2","0-1")[y]:
        issues.append("result")
    ctl = re.fullmatch(r"(\d+)(?:\+(\d+))?",str(g.get("time_control","")))
    base,inc = (int(ctl[1]),int(ctl[2] or 0)) if ctl else (0,0)
    if base < 1:
        issues.append("control")
    if h.get("White","").lower()!=wn or h.get("Black","").lower()!=bn:
        issues.append("identity")
    def rating(x):
        return int(x) if str(x).isdigit() and 0 < int(x) < 10000 else None
    row = (gid,wn,bn,start,end,base,inc,y,rating(w.get("rating")),rating(b.get("rating")),
           rating(h.get("WhiteElo")),rating(h.get("BlackElo")),int(g["rated"]),
           g.get("tournament","") or "",",".join(issues))
    return side,row

def index(root, dest):
    if dest.exists():
        raise FileExistsError(dest)
    if not any(root.glob("*/index.json")):
        raise ValueError("no account index")
    db = sqlite3.connect(dest)
    db.executescript("""
    CREATE TABLE games(g INTEGER PRIMARY KEY, wn TEXT, bn TEXT, start INT, finish INT,
      base INT, inc INT, yw INT, jw INT, jb INT, hw INT, hb INT, rated INT, tour TEXT,
      bad TEXT, conflict INT DEFAULT 0);
    CREATE TABLE owners(pid INT, g INT, side INT, PRIMARY KEY(pid,g)) WITHOUT ROWID;
    CREATE TABLE gaps(pid INT, ym TEXT, reason TEXT, PRIMARY KEY(pid,ym));
    CREATE TABLE spans(pid INTEGER PRIMARY KEY, lo TEXT, hi TEXT);
    CREATE TABLE pre(g INTEGER PRIMARY KEY, rw INT, rb INT);
    CREATE TABLE blocked(g INTEGER PRIMARY KEY, reason TEXT);
    CREATE TABLE events(g INTEGER PRIMARY KEY, eid INT, split TEXT);
    """)
    archive_month_diffs = Counter()
    for marker in sorted(root.glob("*/index.json")):
        info = json.loads(marker.read_text())
        pid = int(info["pid"])
        aliases = {info["username"],info["alias"]}
        db.execute("INSERT INTO spans VALUES (?,?,?)",(pid,info["lo"],info["hi"]))
        for ym, meta in sorted(info["months"].items()):
            try:
                b = (marker.parent/(ym+".json.gz")).read_bytes()
                if digest(b) != meta.get("sha256"):
                    raise ValueError("hash or fetch failure")
                games = json.loads(gzip.decompress(b))["games"]
                if len(games)!=meta["games"]:
                    raise ValueError("row count")
                for game in games:
                    if game.get("rules") is None or game.get("time_class") is None:
                        raise ValueError("unknown rules or time_class")
                    if game["rules"] != "chess" or game["time_class"] != "blitz":
                        continue
                    side,row = parse(game,aliases)
                    gid = row[0]
                    finish_month = datetime.fromtimestamp(row[4],UTC).strftime("%Y-%m")
                    if finish_month != ym:
                        archive_month_diffs[(ym,finish_month)] += 1
                    new = db.execute("INSERT OR IGNORE INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",row)
                    if not new.rowcount:
                        prev = db.execute("SELECT * FROM games WHERE g=?",(gid,)).fetchone()
                        if prev[:-1] != row:
                            db.execute("UPDATE games SET conflict=1 WHERE g=?",(gid,))
                    db.execute("INSERT OR IGNORE INTO owners VALUES (?,?,?)",(pid,gid,side))
            except (KeyError,TypeError,ValueError,OSError,EOFError,OverflowError) as e:
                db.execute("INSERT INTO gaps VALUES (?,?,?)",(pid,ym,str(e)))
        db.commit()
    db.execute("CREATE INDEX sides ON owners(g,side)")
    db.execute("""UPDATE games SET conflict=1 WHERE g IN
        (SELECT g FROM owners GROUP BY g,side HAVING count(*)>1)""")
    db.commit()
    for table in ("spans","games","owners","gaps"):
        print(table,db.execute("SELECT count(*) FROM "+table).fetchone()[0])
    print("issues",db.execute("SELECT bad,conflict,count(*) FROM games GROUP BY 1,2").fetchall())
    print("archive month differs from UTC finish",sum(archive_month_diffs.values()),sorted(archive_month_diffs.items()))
    db.close()

def import_csv(db, table, path):
    formats = {"pre": ["g","rw","rb"], "events":["g","eid","split"],"blocked":["g","reason"]}
    cols = formats[table]
    with open(path,encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != cols:
            raise ValueError(cols)
        for r in reader:
            vals = [r[c] if c in ("split","reason") else int(r[c]) for c in cols]
            if table=="pre" and not all(0<x<10000 for x in vals[1:]):
                raise ValueError("bad rating")
            if table=="events" and (vals[1]<=0 or vals[2] not in ("valid","test","seen")):
                raise ValueError("bad event")
            db.execute("INSERT INTO "+table+" VALUES ("+",".join("?"*len(cols))+")",vals)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    a = p.parse_args()
    index(a.root,a.dest)
```

### A.4　diagnose.py

<!-- script: diagnose.py -->
```python
"""Training-period diagnostic, never a source of features."""
import sqlite3,sys,collections
from index_games import stamp
db=sqlite3.connect(sys.argv[1])
a,b=stamp("2025-01"),stamp("2025-11")
pairs=collections.Counter()
checks=collections.Counter()
for pid, in db.execute("SELECT pid FROM spans WHERE pid NOT IN (SELECT pid FROM gaps)"):
    prev=None
    for row in db.execute("""SELECT side,start,finish,yw,jw,jb,hw,hb,rated,bad,conflict
        FROM owners JOIN games USING(g) WHERE pid=? AND start>=? AND finish<?
        ORDER BY finish,g""",(pid,a,b)):
        side,t,end,y,jw,jb,hw,hb,rated,bad,conflict=row
        cur=(end,2-y if side else y, jb if side else jw, hb if side else hw)
        if not rated or bad or conflict or not cur[2] or not cur[3]:
            prev=None
            continue
        if prev and prev[0]<t:
            pairs["total"]+=1
            pairs["header_eq_current_json"]+=int(cur[3]==cur[2])
            pairs["header_eq_prior_json"]+=int(cur[3]==prev[2])
            for src,k in (("json",2),("pgn",3)):
                delta=cur[k]-prev[k]
                for at,y0 in (("prior",prev[1]),("current",cur[1])):
                    if y0==1: continue
                    checks[src,at,"total"]+=1
                    checks[src,at,"matches"]+=int(delta*(1-y0)>0)
        prev=cur
print(dict(pairs))
for src in ("json","pgn"):
    for at in ("prior","current"):
        n=checks[src,at,"total"]
        print(src,at,n,checks[src,at,"matches"]/n if n else None)
```

### A.5　events.py

<!-- script: events.py -->
```python
"""Build an event membership file independent of scores and rating thresholds."""
import csv,sqlite3,sys
from urllib.parse import urlsplit

db=sqlite3.connect(sys.argv[1])
spec={}
with open(sys.argv[2],encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        s=r["slug"]
        if s in spec or r["split"] not in ("valid","test","seen"):
            raise ValueError(s)
        spec[s]=r
observed={s:set() for s in spec}
for g,url in db.execute("SELECT g,tour FROM games WHERE tour!=''"):
    slug=urlsplit(url).path.rstrip("/").split("/")[-1]
    if slug in observed:
        observed[slug].add(g)
out=[]
used=set()
for slug,r in spec.items():
    ids=observed[slug]
    if r.get("verified_ids"):
        with open(r["verified_ids"]) as f:
            ref={int(x.strip()) for x in f if x.strip()}
        if not ids.issubset(ref):
            raise ValueError(("conflicting membership",slug))
        ids=ref
    expected=int(r["expected_games"])
    if expected<=0 or len(ids)!=expected or used & ids:
        raise ValueError(("reconcile",slug,len(ids),expected))
    used |= ids
    out.extend((g,int(r["eid"]),r["split"]) for g in sorted(ids))
if not out:
    raise ValueError("no games")
with open(sys.argv[3],"x",newline="") as f:
    w=csv.writer(f)
    w.writerow(["g","eid","split"])
    w.writerows(out)
```

### A.6　pack.py

<!-- script: pack.py -->
```python
"""Export fixed-size records from a read-only index plus a reviewed rating source."""
import argparse, collections, json, sqlite3
from pathlib import Path
import numpy as np
from index_games import stamp, import_csv

ROW = np.dtype([("g","<i8"),("pid","<i8"),("side","<i4"),("y","<i4"),
                ("r","<i4"),("t","<i8"),("eid","<i8"),("hist","<i8",(15,)),
                ("x","<f4",(16,7))])
LO, VAL, CUT, END = map(stamp,["2025-01","2025-11","2026-01","2027-01"])

def readbin(f):
    f = Path(f)
    if not f.stat().st_size or f.stat().st_size % ROW.itemsize:
        raise ValueError("empty or damaged "+str(f))
    return np.memmap(f,dtype=ROW,mode="r")

def pack(a):
    a.out.mkdir(parents=True,exist_ok=False)
    # TEMP tables shadow the empty templates, leaving the input DB untouched.
    db = sqlite3.connect(Path(a.db).resolve().as_uri()+"?mode=ro",uri=True)
    for tab in ("pre","events","blocked"):
        ddl = db.execute("SELECT sql FROM sqlite_master WHERE name=?",(tab,)).fetchone()[0]
        db.execute(ddl.replace("CREATE TABLE","CREATE TEMP TABLE",1))
        if getattr(a,tab,None):
            import_csv(db,tab,getattr(a,tab))
    if a.events and db.execute("SELECT eid FROM events GROUP BY eid HAVING count(DISTINCT split)>1").fetchone():
        raise ValueError("event crosses splits")
    names = ("valid","test","seen") if a.events else ("train","blitz")
    streams = {n:open(a.out/(n+".bin"),"wb") for n in names}
    stats = collections.Counter()
    rating = "z.hw,z.hb" if a.verified_headers else "p.rw,p.rb"
    sql = f"""SELECT z.g,o.side,z.start,z.finish,z.base,z.inc,z.yw,{rating},
             z.bad,z.conflict,k.g,e.eid,e.split
             FROM owners o JOIN games z ON o.g=z.g
             LEFT JOIN pre p ON p.g=z.g LEFT JOIN blocked k ON k.g=z.g
             LEFT JOIN events e ON e.g=z.g WHERE o.pid=? ORDER BY z.finish,z.g"""
    for pid,lo,hi in db.execute("SELECT * FROM spans ORDER BY pid"):
        if not a.events and (stamp(lo)>LO or stamp(hi)!=CUT):
            raise ValueError("core coverage dates")
        holes = []
        for (ym,) in db.execute("SELECT ym FROM gaps WHERE pid=?",(pid,)):
            year,month = map(int,ym.split("-"))
            nxt = f"{year+int(month==12):04d}-{month%12+1:02d}"
            holes.append((stamp(ym),stamp(nxt)))
        h = collections.deque(maxlen=15)
        rows = list(db.execute(sql,(pid,)))
        ties = collections.Counter(r[3] for r in rows)
        prev = stamp(lo)-1
        for g,side,t,end,base,inc,yw,rw,rb,bad,conflict,blocked,eid,split in rows:
            stats["owner_rows"] += 1
            if any(prev < b and end >= s for s,b in holes):
                h.clear()
            invalid_month = any(s<=end<b for s,b in holes)
            overlap = t <= prev
            prev = end
            if invalid_month or bad or conflict or blocked is not None or ties[end]>1:
                stats["invalid"] += 1
                h.clear()
                continue
            if not (rw and rb):
                stats["no_pre"] += 1
                h.clear()
                continue
            if overlap:
                stats["touch_or_overlap"] += 1
                h.clear()
            me,opp,y = (rb,rw,2-yw) if side else (rw,rb,yw)
            q = np.array([me-opp,(me+opp)/2,0,0,0,base,inc],dtype=np.float32)
            dest = None
            if a.events and eid is not None:
                ok = (split=="valid" and VAL<=t<=end<CUT) or (
                    split in ("test","seen") and CUT<=t<=end<END)
                if not ok:
                    raise ValueError(("bad event date",eid,g))
                dest = split
            if not a.events:
                if LO<=t<=end<VAL:
                    dest = "train"
                elif VAL<=t<=end<CUT:
                    dest = "blitz"
            if dest is not None and len(h)==15:
                if not (h[-1][1]<t and len(set([g]+[r[0] for r in h]))==16):
                    raise RuntimeError(("bad window",pid,g))
                record = np.empty(1,dtype=ROW)
                record[0] = (g,pid,side,y,me,t,eid or 0,
                             [r[0] for r in h],[r[2] for r in h]+[q])
                streams[dest].write(record.tobytes())
                stats[dest] += 1
                if me>=2300:
                    stats[dest+"_high"] += 1
            elif dest:
                stats[dest+"_short"] += 1
            past = q.copy()
            past[2+y] = 1.0
            h.append((g,end,past))
    for f in streams.values():
        f.close()
    print(stats)
    if a.events:
        print("event targets",db.execute("SELECT split,count(*) FROM events GROUP BY split").fetchall())
    db.close()
    (a.out/"counts.json").write_text(json.dumps(stats,indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("out",type=Path)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--verified-headers",action="store_true")
    m.add_argument("--pre")
    p.add_argument("--events")
    p.add_argument("--blocked")
    pack(p.parse_args())
```

### A.7　audit.py

<!-- script: audit.py -->
```python
"""Count records, effective weights and per-rating coverage before training."""
import argparse
import numpy as np
from fit import MODES, weights
from pack import readbin

def audit(path):
    data = readbin(path)
    r = data["r"].astype(float)
    g = data["g"].copy()
    side = data["side"].copy()
    y = data["y"].copy()
    if not np.isin(side,[0,1]).all() or not np.isin(y,[0,1,2]).all():
        raise ValueError("bad side or label")
    if len(np.unique(2*g+side))!=len(data):
        raise ValueError("duplicate (game,side)")
    unique = len(np.unique(g))
    print(path,"views",len(data),"games",unique,"pairs",len(data)-unique,
          "people",len(np.unique(data["pid"])),"high",int((r>=2300).sum()))
    for mode in MODES:
        w = weights(r,mode)
        if w.sum()==0:
            print(mode,"EMPTY")
            continue
        print(mode,"active",int((w>0).sum()),"ESS",round(w.sum()**2/(w@w)))
        print("low high N players W D L weight_fraction")
        edges = (0,1000,1500,2000,2300,2500,2700,2900,3100,10000)
        for lo,hi in zip(edges,edges[1:]):
            j = (r>=lo)&(r<hi)
            print(lo,hi,int(j.sum()),len(np.unique(data["pid"][j])),
                  *np.bincount(y[j],minlength=3),round(w[j].sum()/w.sum(),6))
    return np.unique(g)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths",nargs="+")
    a = p.parse_args()
    prior = np.array([],dtype=np.int64)
    for path in a.paths:
        ids = audit(path)
        if len(np.intersect1d(prior,ids)):
            raise ValueError("overlapping targets in different splits")
        prior = np.union1d(prior,ids)
```

### A.8　fit.py

<!-- script: fit.py -->
```python
"""One independent process per GPU. This entry point never opens a test file."""
import argparse, hashlib, json, math, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pack import readbin

CONT = [0,1,5,6]
MODES = ("uniform","linear","exp","cut2300")
class WDL(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(7,64)
        self.pos = nn.Parameter(torch.randn(1,16,64)*0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(64,4,256,dropout=0.1,activation="gelu",
                                       batch_first=True,norm_first=True)
            for _ in range(3)])
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64,3)
    def forward(self,x):
        h = self.proj(x)+self.pos
        for layer in self.blocks:
            h = layer(h)
        return self.head(self.norm(h[:,-1]))

def weights(r,mode):
    if mode=="uniform": return np.ones_like(r)
    if mode=="linear": return r/2000
    if mode=="exp": return np.exp2((r-2000)/500)
    if mode=="cut2300": return (r>=2300).astype(float)
    raise ValueError(mode)

def moments(data):
    s = np.zeros(4)
    ss = np.zeros(4)
    for i in range(0,len(data),16384):
        x = data["x"][i:i+16384].astype(np.float64)
        q = x[:,15]
        if (not np.isfinite(x).all() or q[:,2:5].any()
            or not (x[:,:15,2:5].sum(-1)==1).all()
            or not np.array_equal(q[:,1]+q[:,0]/2,data["r"][i:i+len(x)])):
            raise ValueError("invalid inputs")
        c = q[:,CONT]
        s += c.sum(0)
        ss += (c*c).sum(0)
    avg = s/len(data)
    sd = np.sqrt(np.maximum(ss/len(data)-avg*avg,0))
    sd[sd<1e-6] = 1
    return avg.astype("f4"),sd.astype("f4")

def features(records,mu,sd,device):
    x = records["x"].copy()
    x[:,:,CONT] = (x[:,:,CONT] - mu)/sd
    return torch.from_numpy(x).to(device)

@torch.no_grad()
def predict(model,data,mu,sd,device,batch):
    model.eval()
    logits = []
    for i in range(0,len(data),batch):
        x = features(data[i:i+batch],mu,sd,device)
        logits.append(model(x).cpu().double().numpy())
    z = np.concatenate(logits)
    z -= z.max(axis=1,keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1,keepdims=True)

def valid_loss(data,p):
    nll = -np.log(p[np.arange(len(p)),data["y"]].clip(1e-15,1))
    _,i,n = np.unique(data["g"],return_inverse=True,return_counts=True)
    return (nll/n[i]).sum()/len(n)

def sampler(active,batch,seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(active)
    i = 0
    while True:
        parts = []
        left = batch
        while left:
            n = min(left,len(perm)-i)
            parts.append(perm[i:i+n])
            left -= n
            i += n
            if i==len(perm):
                perm = rng.permutation(active)
                i = 0
        yield np.concatenate(parts)

def main(a):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    data = readbin(a.train)
    refit = a.refit_steps is not None
    valid = None if refit else readbin(a.valid)
    if a.batch<1 or a.epochs<1 or (refit and a.refit_steps<1):
        raise ValueError("invalid budget")
    r = data["r"].astype(np.float64)
    w = weights(r,a.mode)
    active = np.flatnonzero(w>0)
    high = int((r>=2300).sum())
    if high==0 or len(active)==0 or not np.isfinite(w).all():
        raise ValueError("check coverage / weights")
    ess = w.sum()**2/(w@w)
    w = (w/w[active].mean()).astype("f4")
    mu,sd = moments(data)
    model = WDL()
    count = sum(p.numel() for p in model.parameters())
    if count!=151811:
        raise ValueError(count)
    init = hashlib.sha256(b"".join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,foreach=False)
    stream = sampler(active,a.batch,a.seed)
    steps = a.refit_steps if refit else a.epochs*math.ceil(len(data)/a.batch)
    check = math.ceil(high/a.batch)
    patience = 3*math.ceil(len(active)/a.batch)
    meta = dict(mode=a.mode,seed=a.seed,init=init,params=count,active=len(active),N=len(data),
                ESS=float(ess),batch=a.batch,mu=mu.tolist(),sd=sd.tolist(),refit=refit)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"meta.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
    best = float("inf")
    picked = 0
    acc = 0.
    start = 0
    for step in range(1,steps+1):
        ix = next(stream)
        part = data[ix]
        x = features(part,mu,sd,device)
        y = torch.tensor(part["y"].copy(),device=device,dtype=torch.long)
        ww = torch.from_numpy(w[ix]).to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = (F.cross_entropy(model(x),y,reduction="none")*ww).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        acc += loss.item()
        if step%check and step!=steps:
            continue
        score = None if refit else float(valid_loss(valid,predict(model,valid,mu,sd,device,a.batch)))
        if score is not None and not math.isfinite(score):
            raise ValueError("invalid score")
        row = dict(step=step,train_loss=acc/(step-start),valid_ll=score,
                   passes=step*a.batch/len(active))
        acc,start = 0.,step
        with open(a.out/"log.jsonl","a") as f:
            f.write(json.dumps(row)+"\n")
        print(row,flush=True)
        if (refit and step==steps) or (not refit and score<best-1e-6):
            picked = step
            if not refit:
                best = score
            temp = a.out/"model.tmp"
            torch.save({"model":model.state_dict(),"meta":meta,"record":row},temp)
            temp.replace(a.out/"model.pt")
            (a.out/"choice.json").write_text(json.dumps(row))
        if not refit and step-picked>=patience:
            break

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=MODES)
    p.add_argument("train")
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",default=42,type=int)
    p.add_argument("--batch",default=1024,type=int)
    p.add_argument("--epochs",default=20,type=int)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--valid")
    m.add_argument("--refit-steps",type=int)
    main(p.parse_args())
```

### A.9　score.py

<!-- script: score.py -->
```python
"""Evaluate a single checkpoint. Feed a target-only event file, never all of 2026."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from fit import WDL, predict
from pack import readbin

def score(data,prob,out):
    out.mkdir(parents=True,exist_ok=False)
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1),1) or (prob<0).any():
        raise ValueError("bad probabilities")
    side = data["side"].copy()
    black = side==1
    p = prob.copy()
    p[black] = p[black,::-1]
    y = np.where(black,2-data["y"],data["y"])
    df = pd.DataFrame({k:data[k].copy() for k in ("g","eid","pid","side","t","r")})
    df["y_white"] = y
    cols = ["pW","pD","pL"]
    df[cols] = p
    onehot = np.eye(3)[y]
    df["ll"] = -np.log(p[np.arange(len(p)),y].clip(1e-15,1))
    df["brier"] = ((p-onehot)**2).sum(1)
    df["acc"] = (p.argmax(1)==y).astype(float)
    grp = df.groupby("g",sort=True)
    if (df.duplicated(["g","side"]).any() or (grp["y_white"].nunique()!=1).any()
        or (grp["eid"].nunique()!=1).any() or (grp["t"].nunique()!=1).any()):
        raise ValueError("duplicate or inconsistent views")
    game = grp[["eid","y_white","t"]].first()
    game["views"] = grp.size()
    game[["ll","brier","acc"]] = grp[["ll","brier","acc"]].mean()
    game[cols] = grp[cols].mean()
    game["tv"] = ((grp[cols].max()-grp[cols].min()).sum(1)/2).where(game.views==2)
    q = game[cols].to_numpy()
    target = game.y_white.to_numpy()
    game["fused_ll"] = -np.log(q[np.arange(len(q)),target].clip(1e-15,1))
    game["fused_brier"] = ((q-np.eye(3)[target])**2).sum(1)
    game["fused_acc"] = (q.argmax(1)==target).astype(float)
    if (game.fused_ll > game.ll+1e-10).any():
        raise ValueError("check probability fusion")
    metrics = ["ll","brier","acc","fused_ll","fused_brier","fused_acc"]
    e = game.groupby("eid")[metrics].mean()
    e["games"] = game.groupby("eid").size()
    s = dict(games=len(game),views=len(df),pairs=int((game.views==2).sum()),
             game_mean=game[metrics].mean().to_dict(),event_mean=e[metrics].mean().to_dict())
    df.to_parquet(out/"views.parquet",index=False)
    game.reset_index().to_parquet(out/"games.parquet",index=False)
    e.to_csv(out/"events.csv")
    (out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("data")
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",default="cuda:0")
    a = parser.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    model = WDL().to(a.device)
    model.load_state_dict(ck["model"])
    data = readbin(a.data)
    mu,sd = [np.array(ck["meta"][k],dtype="f4") for k in ("mu","sd")]
    score(data,predict(model,data,mu,sd,a.device,1024),a.out)
```

### A.10　smoke.py

<!-- script: smoke.py -->
```python
"""Offline test with made-up accounts. No network access."""
import gzip,json,subprocess,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from collect import digest
from pack import readbin
from fit import weights,MODES
import pandas as pd
HERE = Path(__file__).resolve().parent

def run(script,*args):
    subprocess.run([sys.executable,str(HERE/(script+".py")),*map(str,args)],check=True)

def fake(g,ym,i):
    start = datetime.fromisoformat(ym+"-01T12:00:00+00:00").timestamp()+i*600
    dt = datetime.fromtimestamp(start,timezone.utc)
    result,w,b = [("1-0","win","resigned"),("1/2-1/2","agreed","agreed"),
                  ("0-1","checkmated","win")][i%3]
    headers = dict(White="One",Black="Two",WhiteElo="2400",BlackElo="2200",
                   UTCDate=dt.strftime("%Y.%m.%d"),UTCTime=dt.strftime("%H:%M:%S"),Result=result)
    return dict(rules="chess",time_class="blitz",time_control="300",end_time=int(start)+240,
                url="https://www.chess.com/game/live/"+str(g), rated=True,
                white=dict(username="one",rating=2401,result=w),
                black=dict(username="two",rating=2199,result=b),
                pgn="\n".join(f'[{k} "{v}"]' for k,v in headers.items()))

def check(root):
    for pid,user in enumerate(["one","two"],1):
        home=root/"raw"/str(pid)
        home.mkdir(parents=True)
        info = dict(pid=pid,username=user,alias=user,lo="2024-01",hi="2026-01",months={})
        for month,first,count in (("2024-12",1,15),("2025-01",16,32),("2025-03",48,20),
                                  ("2025-11",68,18)):
            games = [fake(first+i,month,i) for i in range(count)]
            games.append(dict(games[0],time_class="bullet"))
            games.append(games[0])
            b=gzip.compress(json.dumps({"games":games[::-1]}).encode())
            (home/(month+".json.gz")).write_bytes(b)
            info["months"][month]=dict(sha256=digest(b),games=len(games))
        info["months"]["2025-02"]={"error":"synthetic gap"}
        (home/"index.json").write_text(json.dumps(info))
    db=root/"idx.db"
    run("index_games",root/"raw",db)
    events=root/"events.csv"
    events.write_text("g,eid,split\n"+"".join(f"{i},800,valid\n" for i in range(68,86)))
    run("pack",db,root/"core","--verified-headers")
    run("pack",db,root/"eval","--verified-headers","--events",events)
    train,valid = root/"core"/"train.bin",root/"eval"/"valid.bin"
    tr,va=readbin(train),readbin(valid)
    assert len(tr)==74 and len(va)==36
    assert list(tr[0]["hist"])==list(range(1,16))
    assert 48 not in tr["g"] and 62 not in tr["g"] and 63 in tr["g"]
    assert not tr["x"][:,15,2:5].any()
    assert tr["y"][0]==0 and tr["y"][37]==2
    assert tr["r"][0]==2400 and tr["r"][37]==2200
    assert np.allclose(weights(np.array([2299,2300]),"cut2300"),[0,1])
    assert np.allclose(weights(np.array([1500,2000,2500]),"exp"),[.5,1,2])
    run("audit",train,valid)
    inits=set()
    for mode in MODES:
        out=root/mode
        run("fit",mode,train,out,"--valid",valid,"--device","cpu","--batch",16,"--epochs",1)
        run("score",out/"model.pt",valid,out/"scores","--device","cpu")
        meta=json.loads((out/"meta.json").read_text())
        inits.add(meta["init"])
        assert meta["active"]==(37 if mode=="cut2300" else 74)
        table=pd.read_parquet(out/"scores"/"games.parquet")
        expected=json.loads((out/"choice.json").read_text())["valid_ll"]
        assert (table.views==2).all() and np.isclose(table.ll.mean(),expected,atol=1e-6)
    assert len(inits)==1
    print("PASS: 4 modes, identical initialization, gaps, windows, views and scoring")

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        check(Path(d))
```

---

[返回开头的实验口径](#spec) · [回到数据清洗](#data) · [回到四卡训练](#training)
