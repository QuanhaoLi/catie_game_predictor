# Chess.com Blitz WDL Transformer — Full Dataset Construction v2.0

现在正式进入全量数据集构建阶段。

请直接在现有项目基础上完成工程开发、数据采集、清洗、特征构建、数据集打包和质量验证。

本次任务已经确定全部主要技术路线，不需要再次向我确认是否扩大数据规模，也不需要再次进行小规模试抓。

你的任务是实际执行并完成整个数据工程，不是提供实施建议。

---

# 0. 项目现状

本地项目目录：本仓库 checkout 根目录。远端工作目录可使用 `~/game_predictor`。

远端项目目录

~/game_predictor

当前基准 Git 提交

807e946

现有项目结构包括：

- data_processing/
- train/
- test/
- docs/
- inputs/
- reports/
- environment.yml
- run_dev.sh

首先阅读现有项目代码、实验手册、机器配置说明、试抓报告和评级审计报告。

重点阅读：

- docs/Blitz_WDL_150K_v1.0.md
- docs/machine.md
- reports/pilot-500-summary.md
- reports/field-audit-500.md
- inputs/roster_differences.csv

当前已完成：

- 项目基础工程搭建
- 远端 Conda predictor 环境
- PyTorch 2.7.1+cu118
- 四张 V100 GPU UUID 白名单配置
- 4,858 个候选棋手名单
- 500 个账号的完整试抓
- 1,323,069 个独立 Standard Blitz 对局
- 1,326,230 个账号视角记录
- SQLite 索引
- 初步等级分字段审计

上述数字来自上一轮执行报告，请从实际文件核验。

所有已有有效数据必须复用。

禁止删除已有原始数据。
禁止无必要地重新下载已经验证的数据。
禁止推翻当前项目重新搭建。
禁止将原始大文件、机器配置、私人连接信息提交至 Git。

本文件的最新技术决策优先于旧实验手册中的冲突内容。

---

# 1. 研究目标

训练一个约 150K 参数的小型 Transformer，根据单个棋手的最近 15 盘 Blitz 历史，以及当前对局的双方等级分和时控，预测该棋手下一盘比赛的结果概率。

输出类别：

0 = Win
1 = Draw
2 = Loss

输出形式：

P(Win)
P(Draw)
P(Loss)

使用 Softmax 得到完整概率分布。

最终研究以下问题：

1. 历史对局序列是否能够提供超出当前 Elo 的预测信息。
2. Transformer 是否能够学习近期表现、等级分变化和对手强度之间的关系。
3. 高等级分棋手的训练样本是否应该获得更高权重。
4. 不同训练权重是否改善模型在 Titled Tuesday 上的泛化表现。
5. 模型输出的三分类概率是否具有良好的准确性和校准性。

本项目只使用比赛元数据。

不使用棋谱走法、棋盘局面、Stockfish、开局名称或棋手身份进行预测。

---

# 2. 模型规模及数据规模

## 2.1 模型规模

保持原实验手册已经确定的模型架构。

目标参数量：

151,811 trainable parameters

约 150K 参数。

不扩大模型。
不增加模型深度。
不修改现有 Transformer 基本架构。
不引入棋手 ID Embedding。

输入序列长度：

16

其中：

- 15 个历史对局 Token
- 1 个当前目标对局 Token

每个 Token 包含 7 个数值特征。

模型输入形状：

[batch_size, 16, 7]

模型输出形状：

[batch_size, 3]

## 2.2 正式数据规模

本次数据集建设目标为：

至少 5,000,000 个有效且独立的 2025 年目标对局。

注意这里指的是经过完整清洗、去重、历史窗口构建后，至少能够产生一个有效预测样本的真实对局数量。

不允许使用原始返回的全部 API 对局数量代替这一指标。

按照每个独立目标对局至少产生一个样本计算：

5,000,000 / 151,811 ≈ 32.94

即至少约 33 个监督训练样本对应一个模型参数。

单遍训练至少处理：

5,000,000 × 16 = 80,000,000

即 8000 万个输入 Token 位置。

这里的 Token 数量包含滑动窗口造成的重复历史。

不能将其解释成 8000 万个独立对局，也不能直接套用大语言模型的 Scaling Law。

500 万盘是本实验的工程数据预算，需要通过后续学习曲线验证数据规模是否充分。

## 2.3 数据规模分级

构建完整数据集的同时，为后续 Scaling Experiment 支持以下规模：

| Level | 有效独立目标对局 |
|---|---:|
| S1 | 100,000 |
| S2 | 250,000 |
| S3 | 500,000 |
| S4 | 1,000,000 |
| S5 | 2,500,000 |
| S6 | 5,000,000 |
| Full | 全部有效数据 |

要求：

- 所有规模共享同一份底层数据。
- 不重复复制各规模的数据文件。
- 使用索引文件实现不同规模的数据读取。
- 使用固定 seed=42。
- 对目标 game_id 进行稳定哈希排序。
- 小规模数据集必须是大规模数据集的子集。
- 同一盘棋产生的两个视角必须一起进入同一个规模。
- 保留完整的历史上下文。
- 不能通过打乱原始时间线后再生成历史窗口。
- 各规模独立统计等级分分布及 W/D/L 分布。
- 不允许通过测试集表现筛选训练子集。

本次只需要准备好这些数据索引。

暂不启动 Scaling Experiment 的正式训练。

## 2.4 数据规模扩充策略

当前 500 个账号产生约 132 万个独立原始 Standard Blitz 对局。

平均每个账号约贡献 2646 盘原始对局。

按照这一数量简单外推：

| 核心账号数量 | 预计原始对局规模 |
|---|---:|
| 500 | 132 万 |
| 1000 | 265 万 |
| 2000 | 529 万 |
| 3000 | 794 万 |
| 4000 | 1058 万 |
| 4858 | 1285 万 |

上述数据仅作为资源规划估计。

实际数量需要考虑：

- 棋手活跃程度
- 2024 年历史预热数据
- 2025 年目标时间范围
- 双方重复对局
- 无效数据
- 历史窗口不足
- 缺失评级
- 时间冲突

因此，本轮直接完成现有全部 4858 个候选账号的采集。

无需在 1000、2000、3000 个账号时暂停等待人工确认。

已有 500 个账号必须复用。

剩余约 4358 个账号直接加入正式采集队列。

即使在名单处理完毕之前达到 500 万有效目标，也要完成已经冻结的这批候选名单，保留全部有效数据。

如果全部 4858 个账号处理结束后，2025 年有效独立目标仍不足 500 万盘，自动按照后文规则扩充候选名单。

不人为丢弃超出 500 万的有效数据。

---

# 3. 最终确定的数据采集方案

## 3.1 数据来源

Chess.com Published Data API

https://www.chess.com/news/view/published-data-api

使用以下公开接口：

GET https://api.chess.com/pub/player/{username}

GET https://api.chess.com/pub/player/{username}/games/archives

GET https://api.chess.com/pub/player/{username}/games/{YYYY}/{MM}

GET https://api.chess.com/pub/tournament/{slug}

GET https://api.chess.com/pub/tournament/{slug}/{round}

使用符合官方要求的 User-Agent 和访问方式。

## 3.2 核心采集逻辑

以棋手为单位下载完整的月档案。

对于每一个核心棋手：

1. 获取账号信息。
2. 确认稳定 player_id 和规范用户名。
3. 获取公开月档案索引。
4. 定位研究时间范围内的所有可用月份。
5. 下载每一个月的完整对局。
6. 验证响应格式及完整性。
7. 在本地提取 Standard Blitz。
8. 建立该棋手的完整时间序列。
9. 按时间顺序构建滑动窗口。
10. 将有效训练样本写入统一的数据集。

非常重要：

不需要为训练集中每盘棋的对手单独补抓历史。

不需要递归抓取对手的对手。

不需要建立覆盖全站所有玩家的等级分数据库。

不需要对历史 15 盘中的参赛对手额外发送 API 请求。

训练集使用本文件第 6 节规定的等级分近似方案。

## 3.3 时间范围

所有时间统一使用 UTC。

核心采集范围：

2024-01-01 00:00:00 UTC
至
2026-01-01 00:00:00 UTC

左闭右开。

完整采集 2024 年和 2025 年公开档案。

2024 年主要用于：

- 候选账号来源
- 历史窗口预热
- 2025 年初的历史补全
- 数据质量检查

2025 年用于：

- 模型训练
- 模型验证
- 最终冻结方案后的全年重训

2026 年用于：

- Titled Tuesday 独立测试

训练数据采集程序不允许主动下载 2026 年比赛结果。

2026 年测试数据使用独立程序、独立目录和独立配置管理。

## 3.4 对局筛选条件

必须满足：

game["rules"] == "chess"

game["time_class"] == "blitz"

保留所有合法的 Standard Blitz 时控。

例如：

- 3+0
- 3+1
- 3+2
- 5+0
- 5+3
- 其他 Chess.com 官方归类为 Blitz 的时控

不要自行根据秒数重新分类 time_class。

排除：

- Bullet
- Rapid
- Daily
- Chess960
- Bughouse
- Crazyhouse
- 其他非 Standard Chess 变体

按照原实验约定保留有效的 rated 和 unrated Standard Blitz。

分别统计两类数据。

只有 rated 对局能够更新用于下一盘预测的本人计分评级状态。

不得将异常、取消或无明确结果的对局强行映射到 W/D/L。

---

# 4. 候选棋手名单

## 4.1 已有名单

继续使用当前项目已经验证的四场赛事及完整轮次名单。

| 赛事 | 实际轮次名单人数 |
|---|---:|
| Early Titled Tuesday 2024-12-17 | 767 |
| Arena Kings 3826681 | 1425 |
| 5+0 Blitz 3898581 | 1713 |
| 3+0 Blitz 3907989 | 998 |

四场名单合并后：

4858 个候选用户名。

上述人数需要与实际项目中的名单文件重新核对。

不要使用赛事首页的 registered_user_count 直接替代实际参赛名单。

## 4.2 去重和处理顺序

统一执行：

- 用户名转换为小写。
- 删除首尾空格。
- 使用稳定 player_id 进行账号去重。
- 保留原始用户名和规范用户名。
- 维护用户名变更映射。
- 记录无法解析的账号。

使用已经确定的排序方法：

SHA256("42|" + username)

保证处理顺序可复现。

已有 500 个账号无需重复采集。

不能根据棋手的胜率、表现、当前排名或 2026 年比赛情况选择训练棋手。

## 4.3 候选名单自动扩展

如果全部 4858 个账号处理完成后仍然不足 500 万有效目标对局，按以下顺序自动追加候选账号：

优先级 1：

2024 年其他月份的 Titled Tuesday。

优先级 2：

2024 年其他 Arena Kings。

优先级 3：

2024 年其他普通 Standard Blitz Arena。

优先级 4：

已有核心棋手在 2024 年遇到的对手。

新增候选名单同样进行：

- 用户名规范化
- player_id 去重
- seed=42 固定排序
- 来源登记
- 批次冻结
- 全部月份采集

每次扩充建议增加 500–1000 个核心账号。

这是为了扩大完整棋手时间序列的数量，不是对每一盘训练数据补抓对手等级分。

禁止无限递归扩展账号网络。

## 4.4 不进行等级分采样控制

本实验暂不进行：

- 各等级分人数配额
- 各等级分对局数量配额
- 单个棋手最大贡献限制
- 高分局过采样
- 低分局下采样
- W/D/L 类别重采样

先完整获取数据，然后统计真实分布。

通过四组训练权重实验研究等级分分布带来的影响。

---

# 5. 原始数据和数据库设计

尽量复用现有 SQLite 索引结构。

允许在保持向前兼容的前提下进行迁移和优化。

不得直接覆盖唯一一份已有数据库。

建议将数据分为以下逻辑层。

## 5.1 Players

至少包含：

- player_id
- player_uuid
- original_username
- canonical_username
- source_event
- cohort_batch
- is_core_player
- download_status
- first_available_month
- last_available_month
- completed_month_count
- failed_month_count
- created_at
- updated_at

## 5.2 Archive Manifest

每个账号每个月份一条记录。

至少包含：

- player_id
- year
- month
- archive_url
- local_path
- download_status
- http_status
- retry_count
- raw_game_count
- blitz_game_count
- file_size
- sha256
- downloaded_at
- validation_status
- error_message

唯一约束：

(player_id, year, month)

必须能够区分：

- 尚未下载
- 下载中
- 下载成功
- 缓存校验通过
- 官方列表不存在该月份
- 请求失败
- 数据损坏
- 待重试

官方档案索引中不存在的月份不能直接等同于下载失败。

## 5.3 Games

每个独立对局只保存一条规范化记录。

至少包含：

- game_id
- game_uuid
- game_url
- white_player_id
- black_player_id
- white_username
- black_username
- white_rating_post
- black_rating_post
- white_result
- black_result
- normalized_result
- start_time
- end_time
- rated
- rules
- time_class
- time_control
- base_seconds
- increment_seconds
- tournament_id
- source_archive
- validation_flags
- conflict_flags

使用稳定 game_id 做全局去重。

同一盘棋可能同时出现在两个核心账号的档案中。

这种情况下：

- Games 表只保留一个独立 game_id。
- 两个棋手各自保留自己的时间线归属关系。
- 两个视角都可以生成训练样本。
- 发生关键字段冲突时记录并隔离。

禁止简单地因为 game_id 已经存在，就删除第二个棋手的历史归属。

## 5.4 Player Games

每个核心棋手的每一盘比赛建立一条视角记录。

至少包含：

- player_id
- game_id
- opponent_id
- opponent_username
- player_rating_post
- opponent_rating_post
- player_result
- start_time
- end_time
- rated
- base_seconds
- increment_seconds
- sequence_index

唯一约束：

(player_id, game_id)

建立索引：

(player_id, end_time, game_id)

(player_id, start_time)

(game_id)

## 5.5 Sample Index

每个有效的目标棋手视角生成一条样本索引。

至少包含：

- sample_id
- target_game_id
- target_player_id
- target_opponent_id
- target_start_time
- target_player_rating_proxy
- target_opponent_rating_proxy
- target_result
- history_game_ids
- split
- rating_policy
- sample_valid
- rejection_reason

历史对局 ID 应当允许回溯到原始索引。

调试和审计字段不得直接进入模型。

---

# 6. 最终确定的等级分处理策略

这是本次任务最重要的技术变更。

实验数据版本命名：

blitz_wdl_v2

训练评级策略命名：

mixed_rating_proxy_v1

## 6.1 已经确认的事实

Chess.com 月档案 JSON 中的 white.rating 和 black.rating 为赛后等级分。

PGN WhiteElo 和 BlackElo 在现有数据中与 JSON rating 一致。

已经通过官方文档、现有 500 账号字段审计及真实连续比赛检查。

实际案例来源：

https://api.chess.com/pub/player/gothamchess/games/2025/03

| Game ID | Result | Archive Elo | Change |
|---|---|---:|---:|
| 134842754323 | W | 2752 | — |
| 134843353933 | W | 2754 | +2 |
| 134843955587 | L | 2751 | -3 |
| 134844559523 | W | 2755 | +4 |
| 134845753987 | L | 2753 | -2 |
| 134846355835 | W | 2757 | +4 |

本项目不再等待独立的全量赛前评级数据库。

以下训练近似方案已经获得项目负责人明确批准。

## 6.2 历史 15 盘的等级分

历史对局已经在预测时刻之前结束。

因此直接使用该历史对局自身档案中的双方赛后等级分。

定义：

player_elo = historical_game.player_rating_post

opponent_elo = historical_game.opponent_rating_post

elo_diff = player_elo - opponent_elo

elo_mean = (player_elo + opponent_elo) / 2

历史 result 使用该场比赛的真实 W/D/L。

不需要补抓历史对手。

不需要为历史对局重新计算赛前等级分。

## 6.3 第 16 盘训练目标的等级分

本盘预测棋手：

使用本局开始之前，该棋手最近一盘已经结束的 rated Standard Blitz 的赛后等级分。

定义：

player_elo_proxy = last_known_rated_player_elo

必须满足：

rating_source_game.end_time < target_game.start_time

如果前一盘为未计分比赛，向前沿用最近一次已知计分评级状态。

当前对手：

直接使用本盘档案中的对手赛后等级分，作为对手赛前等级分的训练近似值。

定义：

opponent_elo_proxy = target_game.opponent_rating_post

然后计算：

elo_diff = player_elo_proxy - opponent_elo_proxy

elo_mean = (player_elo_proxy + opponent_elo_proxy) / 2

训练目标的 result 输入全部设置为零。

真实 result 仅作为分类监督标签 Y。

严禁将以下数据输入第 16 个 Token：

- 当前棋手本盘赛后等级分
- 当前棋手本盘等级分变化
- 当前棋手本盘真实结果
- 当前棋手本盘比赛时长
- 当前棋手本盘结束原因
- 当前局棋谱或局面

## 6.4 训练近似方案的工程理由

假设双方赛前等级分：

A = 2500
B = 2400

本盘 A 获胜后：

A = 2506
B = 2394

理想赛前输入：

Diff = 100
Mean = 2450

本项目训练近似输入：

Player Elo = 2500
Opponent Elo = 2394

Diff = 106
Mean = 2447

因此：

Diff Error = 6
Mean Error = -3

我们接受这种训练阶段的近似误差，以避免为数百万盘训练样本单独请求对手历史。

但必须明确：

该误差与比赛结果存在关联，属于训练阶段的标签相关测量误差，具有潜在数据泄露风险。

不能在报告中声称这种方法已经被证明完全无偏。

不能将其描述为严格纯赛前训练数据。

需要通过干净验证集以及后续对照实验测量它的影响。

这一风险已经经过项目负责人讨论和批准，不得因此暂停全量数据集构建。

## 6.5 数据处理策略必须可配置

在配置文件中明确提供至少以下评级策略：

mixed_rating_proxy_v1

- 本人使用上一盘可靠计分等级分。
- 对手使用目标局档案中的赛后等级分。
- 仅允许用于训练数据。

strict_pregame_v1

- 双方均使用开局时已知、来源可靠的赛前等级分。
- 用于正式验证、测试和实际推理。

lagged_both_v1

- 双方分别使用开局前最近一次可靠的计分等级分。
- 仅在档案完整性允许时使用。
- 必须明确标注为代理赛前分。

评级策略独立于模型定义和数据下载程序。

未来切换评级策略不得要求重新下载全部核心账号档案。

## 6.6 训练近似误差审计

利用已经采集的核心棋手数据中双方评级历史均可验证的对局，自动生成审计子集。

无需为本项审计额外补抓训练对手。

比较：

- 对手最近一次可靠计分等级分
- 对手目标局赛后等级分
- 对应 Elo Diff 的变化
- 对应 Elo Mean 的变化

报告：

- 样本数量
- 平均误差
- MAE
- RMSE
- Median absolute error
- P90 absolute error
- P95 absolute error
- P99 absolute error
- 最大绝对误差
- 按 Win、Draw、Loss 分组的有符号误差
- 按等级分区间分组的误差
- 按绝对 Elo Diff 分组的误差

明确报告该子集可能偏向高活跃或高等级分棋手。

不允许将代理分之间的误差直接描述为真实赛前分误差。

此审计不得成为正式采集的阻塞条件。

---

# 7. 滑动窗口构建

## 7.1 基本原理

每个核心棋手独立构建时间序列。

严格按照对局实际时间排序。

例如某个棋手具有 1000 盘连续有效 Standard Blitz：

Sample 1

历史游戏：1–15
预测目标：16

Sample 2

历史游戏：2–16
预测目标：17

Sample 3

历史游戏：3–17
预测目标：18

依次类推。

理论最大样本数：

1000 - 15 = 985

实际数量取决于：

- 时间边界
- 历史完整性
- 评级有效性
- 异常对局
- 目标年份
- 数据质量规则

窗口步长固定为 1。

不得使用不重叠窗口。

不得将相邻 16 盘棋整体切块后跳过中间样本。

## 7.2 历史连续性定义

连续历史指该棋手最近 15 盘符合条件的 Standard Blitz。

中间出现 Bullet、Rapid 等其他时控不影响 Blitz 历史连续性。

以下情况必须处理：

- 无法解析的真实 Blitz 对局
- 已知的月档案缺失
- 不可解释的时间冲突
- 对局身份冲突
- 评级状态无法确认

不得直接删除异常真实 Blitz 后，将前后记录拼接成虚假的连续窗口。

出现无法确认的缺口时，清空受影响的历史状态。

重新积累足够历史后继续生成样本。

如果某一局只是不能作为目标预测，但其已知历史元数据完整，可以在其完赛后作为未来样本的历史记录。

## 7.3 时间约束

对于任何样本：

history_game.end_time < target_game.start_time

对于本人评级来源局：

rating_source.end_time < target_game.start_time

不能使用目标局的 end_time 作为预测时刻。

不能仅通过 game_id 数值推断时间顺序。

优先使用可靠的 UTCDate 和 UTCTime 等标签确定开局时间。

同秒时间、重叠对局和缺失时间按原手册保守规则处理，并记录原因。

## 7.4 历史和目标分离

务必保证：

- 历史窗口长度固定为 15。
- 历史窗口不包含目标局。
- 历史窗口没有重复 game_id。
- 历史记录均属于同一个预测棋手。
- 历史 W/D/L 全部从该棋手视角编码。
- 目标局 W/D/L 不进入输入。
- 实际标签与目标棋手视角一致。

目标局在结束后可以成为下一条样本的历史局。

实现时必须注意状态更新时间。

建议逻辑：

for game in chronological_games:

    validate_current_game()

    if history_is_complete:
        build_sample_using_previous_state()

    update_rating_state_after_game()

    append_completed_game_to_history()

    keep_latest_15_games()

绝对禁止先更新本人当前局赛后等级分，再生成本盘输入。

---

# 8. 模型输入定义

## 8.1 特征顺序

每个 Token 固定包含：

0. elo_diff
1. elo_mean
2. result_win
3. result_draw
4. result_loss
5. base_seconds
6. increment_seconds

不得擅自修改顺序。

不得增加额外模型特征。

## 8.2 历史 Token

历史第 1 至第 15 个 Token：

[
    elo_diff,
    elo_mean,
    win,
    draw,
    loss,
    base_seconds,
    increment_seconds
]

结果编码：

Win  = [1, 0, 0]
Draw = [0, 1, 0]
Loss = [0, 0, 1]

例如：

[
    -100,
    2050,
    0,
    0,
    1,
    180,
    2
]

表示：

该棋手面对高 100 分的对手，双方平均等级分 2050，比赛结果为负，时控为 3+2。

## 8.3 目标 Token

第 16 个 Token：

[
    target_elo_diff,
    target_elo_mean,
    0,
    0,
    0,
    base_seconds,
    increment_seconds
]

当前目标结果使用全零向量表示未知。

最终特征张量：

X.shape = [N, 16, 7]

标签：

Y.shape = [N]

数据类型建议：

X = float32
Y = int64，允许在磁盘存储时使用更紧凑的整数类型

保持与现有训练程序兼容。

## 8.4 禁止输入模型的字段

以下字段只能用于审计、索引、数据管理或标签生成：

- player_id
- opponent_id
- username
- title
- white/black
- game_id
- tournament_id
- tournament_name
- Titled Tuesday indicator
- game_url
- absolute_timestamp
- opening
- ECO
- FEN
- PGN moves
- Stockfish evaluation
- accuracy
- target_game_duration
- target_game_termination
- target_player_rating_post
- target_result
- future_rating
- future_games

不区分黑白先手优势。

同一套模型对所有棋手使用相同输入逻辑。

颜色仅用于原始数据解析和结果视角转换。

---

# 9. 数据集时间切分

## 9.1 历史预热

2024-01-01 至 2025-01-01。

仅作为预热历史和辅助数据。

不计入 500 万有效目标预算。

## 9.2 Development Training

2025-01-01 至 2025-11-01。

训练阶段允许使用：

mixed_rating_proxy_v1

所有标准化参数和训练权重归一化参数，只允许基于该训练区间拟合。

## 9.3 Validation

2025-11-01 至 2026-01-01。

保留普通 Blitz 验证候选数据。

重点构建同期 Titled Tuesday 正式验证集。

正式验证必须使用：

strict_pregame_v1

或者在缺乏独立确切赛前分时，使用能够核验时间的：

lagged_both_v1

禁止使用 mixed_rating_proxy_v1 作为正式验证结果。

对于 TT 验证赛事，允许额外采集参赛者历史，以便获得双方目标开局前可靠的评级状态。

这是训练阶段禁止大规模补抓对手规则的明确例外。

如果普通 Blitz 验证集中双方可靠评级不足：

- 保留完整验证候选索引。
- 将具有可靠双方评级的样本单独形成评估子集。
- 报告覆盖率及选择偏差。
- 不得因为完整普通 Blitz 验证集无法取得对手赛前分而阻塞训练数据构建。

所有使用赛后近似分生成的验证样本必须单独标记为诊断数据，不得用于正式模型选择。

## 9.4 Final Training

完成模型选择并冻结方案后：

2025-01-01 至 2026-01-01。

支持使用 2025 全年有效目标重新训练。

重新拟合全年训练数据标准化参数。

本次数据工程需要生成或支持生成对应数据索引。

暂不启动正式重训。

## 9.5 Final Test

2026 年 Titled Tuesday。

严格保持独立。

只允许使用：

- 真实赛前双方等级分
- 或经过完整性核验的双方最近已知等级分代理

所有正式测试禁止使用目标局任一方的赛后等级分。

正式测试期间，已经结束的较早比赛可以用于更新后续比赛的历史窗口。

不允许利用未来轮次结果。

之前已经在旧实验中查看并分析过的赛事必须单独标记为 seen。

至少包括已知的 2026-12-15 场次。

不能把已经用于模型开发的测试数据重新描述成完全未见测试集。

原始 v2.0 计划在编写时规定本轮不启动 2026 年正式测试。后续用户明确
授权测试专用 2026 月档案，并要求构建 Titled Tuesday 测试集；当前执行
规则和清洗流程以 `docs/dataset_pipeline.md` 及
`data_processing/titled_tuesday/tt2026.py` 为准。

---

# 10. 四组训练实验的数据准备

保留原手册中的四组对照实验。

四组实验共享：

- 相同原始数据
- 相同基础样本
- 相同特征定义
- 相同模型结构
- 相同数据切分
- 相同初始化规则
- 相同验证集
- 相同测试集

仅改变训练权重或训练目标筛选条件。

## 10.1 Experiment A — Uniform

所有样本权重：

w_i = 1

作为基础对照组。

## 10.2 Experiment B — Linear Elo Weight

根据目标棋手本人赛前代理等级分进行线性加权。

沿用原实验手册已经定义的线性权重公式。

如当前实现与手册有差异，优先核对并统一。

权重依据：

target_player_rating_proxy

不得使用：

- opponent_rating
- elo_mean
- target_player_rating_post
- player_title

## 10.3 Experiment C — Exponential Elo Weight

采用指数等级分加权。

沿用每增加 500 Elo，原始权重翻倍的定义。

例如：

raw_weight = 2 ** ((player_elo - 2000) / 500)

对应：

| Player Elo | Raw Weight |
|---:|---:|
| 1000 | 0.25 |
| 1500 | 0.50 |
| 2000 | 1.00 |
| 2500 | 2.00 |
| 3000 | 4.00 |
| 3500 | 8.00 |

权重归一化与原手册保持一致。

只通过训练集计算归一化参数。

确保权重有限、非负，没有 NaN 或 Infinity。

## 10.4 Experiment D — High Elo Only

只保留：

target_player_rating_proxy >= 2300

注意：

筛选发生在完整历史窗口构建之后。

不得提前删除 2300 以下的历史对局。

不得要求对手等级分也达到 2300。

不得要求双方平均等级分达到 2300。

不得使用目标局赛后分判断是否达到 2300。

## 10.5 权重统计

每组实验均需生成：

- eligible_samples
- unique_games
- unique_players
- mean_weight
- std_weight
- min_weight
- max_weight
- P50_weight
- P90_weight
- P95_weight
- P99_weight
- Effective Sample Size

ESS 定义：

ESS = (sum(w_i) ** 2) / sum(w_i ** 2)

同时报告：

ESS / N

报告各等级分区间：

- 样本数量占比
- 权重总量占比
- 平均样本权重
- W/D/L 分布

如果 2300+ 数据量明显小于预期，明确报告实际数量。

不得擅自降低 2300 阈值或复制样本以补足数量。

---

# 11. 数值标准化

保持原手册的标准化逻辑。

需要处理的连续变量：

- elo_diff
- elo_mean
- base_seconds
- increment_seconds

分类结果 One-Hot 不参与连续变量标准化。

所有标准化参数必须只从训练数据获得。

不得使用验证集或测试集计算：

- mean
- standard deviation
- quantiles
- clipping thresholds
- weight normalization constants

保存独立的标准化配置文件。

例如：

artifacts/normalization_dev.json

artifacts/normalization_final.json

需要记录：

- 数据版本
- 特征顺序
- 训练区间
- 样本数量
- 均值
- 标准差
- 数值处理规则
- 是否使用截断
- 训练数据指纹

标准化不得覆盖原始数值数据。

保证未来可以切换标准化方法，而无须重新进行原始 API 下载。

---

# 12. 数据存储和训练包

## 12.1 存储原则

所有模型共享同一份基础训练数据。

不要为四组权重实验分别复制训练包。

支持：

- Memory mapping
- Sequential loading
- Random access
- Index-based subsets
- 高效 DataLoader
- 按需计算权重
- 完整样本回溯

优先复用当前项目已有的二进制训练包设计。

如果需要优化 SQLite、Parquet、NumPy memmap 或其他实现，保持原训练接口兼容。

## 12.2 建议目录

data_processing/
    collect/
    clean/
    index/
    features/
    dataset/
    audit/

inputs/
    sources.csv
    cohort.csv
    roster_differences.csv
    cohort_extensions/

raw/
    archives/
    manifests/

indexes/
    games.sqlite
    player_history/
    samples/

datasets/
    blitz_wdl_v2/
        metadata.json
        feature_schema.json
        train/
        validation/
        final_train/
        subsets/
        weights/
        normalization/

reports/
    collection/
    cleaning/
    ratings/
    dataset/
    quality/

logs/
    collection/
    processing/
    packing/

实际目录优先与现有仓库保持一致。

避免无意义的重构。

## 12.3 容量估计

仅考虑 float32 特征：

5,000,000 × 16 × 7 × 4 bytes

约 2.24 GB。

加入标签、目标评级、时间戳、ID、历史索引及审计字段后，按当前记录结构预计约 3 GB 以上。

如果最终有超过 500 万个视角样本，按实际数量线性扩展。

原始压缩档案与 SQLite 索引可能显著大于训练包。

正式启动前必须根据已有 500 账号的真实磁盘占用估算：

- 每账号平均原始数据大小
- 每月平均档案大小
- 每个独立对局的索引大小
- 4858 个账号的预计存储需求
- 数据库索引临时空间
- 训练包预计大小
- 清洗过程中峰值磁盘占用
- 可用磁盘空间

合理设置磁盘安全余量。

避免磁盘写满。

如果磁盘不足，优先：

- 压缩已校验的数据
- 优化临时文件
- 避免重复复制
- 使用已有可用存储目录
- 分片处理

不得擅自删除原始数据或其他项目文件。

---

# 13. 采集性能与稳定性

## 13.1 请求调度

API 下载采用符合官方访问规则的串行请求。

优先使用：

- requests.Session
- HTTP Connection Reuse
- 本地缓存
- Conditional Requests（如果适用）
- 合理 Timeout
- 有限次数重试
- Exponential Backoff
- HTTP 429 Retry-After

不使用代理池。
不通过多个进程绕过访问限制。
不通过频繁重新建立连接增加请求压力。

下载与本地处理解耦。

允许以下工作并行：

- JSON 解析
- 原始数据压缩
- 文件完整性校验
- 元数据提取
- SQLite 批量写入
- Parquet 转换
- 数据统计
- 窗口构建

不要将所有处理逻辑塞进单个网络阻塞循环。

## 13.2 缓存与断点续传

必须支持月份级断点续传。

例如：

账号 A 已成功下载 2024-01 至 2025-06。

程序意外退出。

重启后直接从缺失月份继续。

不得重新下载此前已经成功保存和校验的月份。

每个月份下载完成后立即更新持久化状态。

采用原子写入：

临时文件写入
完整性检查
原子重命名
更新 Manifest

处理程序异常退出产生的 .part 文件。

避免单个账号全部月份下载结束后才保存进度。

## 13.3 失败处理

针对：

- Account not found
- Account renamed
- Account closed
- Missing archive
- Invalid JSON
- Timeout
- Network failure
- HTTP 429
- HTTP 5xx
- Invalid PGN headers
- Missing rating
- Inconsistent game metadata

分别记录明确失败原因。

对于可重试错误执行有限重试。

对于单个不可用账号，记录后继续处理其他账号。

如果出现全局性的 API 访问限制或持续 HTTP 403，应当暂停网络采集并保留进度，同时继续完成已有数据可以支持的离线处理。

## 13.4 实时进度

至少每 60 秒输出一次可读进度。

同时生成机器可读的 progress.json。

必须包含：

- pipeline_version
- start_time
- elapsed_time
- current_stage
- total_candidate_accounts
- completed_accounts
- skipped_cached_accounts
- failed_accounts
- pending_accounts
- expected_archive_months
- downloaded_archive_months
- failed_archive_months
- raw_games
- standard_blitz_games
- unique_games
- player_views
- usable_target_games
- usable_samples
- high_elo_samples
- requests_completed
- average_request_latency
- rolling_requests_per_second
- downloaded_bytes
- current_disk_usage
- free_disk_space
- estimated_time_remaining
- last_success_timestamp
- last_error

ETA 根据实际下载速度和剩余可用月份动态估算。

不要直接使用固定假设生成虚假预计完成时间。

暂不可计算的指标使用 null 或 N/A，不能编造数字。

---

# 14. 数据统计和研究报告

全部统计应由程序自动生成，并保存 CSV、JSON 或 Parquet 等机器可读结果以及 Markdown 汇总报告。

## 14.1 Dataset Summary

至少包含：

- 候选用户名数量
- 独立 player_id 数量
- 成功账号数量
- 失败账号数量
- 成功月份数量
- 失败月份数量
- 原始对局总数
- Standard Blitz 总数
- 去重独立对局数量
- 2024 年预热局数
- 2025 年目标候选局数
- 可用历史窗口数量
- 最终有效目标局数
- 最终训练视角样本数
- 单视角对局数量
- 双视角对局数量
- 有效训练棋手数量
- 验证集数量
- 数据保留比例
- 数据占用空间

## 14.2 Player Elo Distribution

以预测目标棋手本人代理赛前等级分为依据。

等级分区间：

[0, 1000)
[1000, 1500)
[1500, 1800)
[1800, 2000)
[2000, 2200)
[2200, 2300)
[2300, 2400)
[2400, 2500)
[2500, 2600)
[2600, 2700)
[2700, 2800)
[2800, 2900)
[2900, 3000)
[3000, +∞)

每个区间报告：

- unique_players
- unique_games
- samples
- sample_percentage
- wins
- draws
- losses
- win_rate
- draw_rate
- loss_rate
- mean_opponent_elo
- mean_abs_elo_diff
- mean_player_elo

同时统计四组权重实验在各区间的有效权重占比。

## 14.3 Elo Difference Distribution

按照绝对等级分差分组：

[0, 25)
[25, 50)
[50, 100)
[100, 150)
[150, 200)
[200, 300)
[300, 400)
[400, 500)
[500, +∞)

报告：

- 样本数量
- 强方获胜率
- 弱方获胜率
- 和棋率
- 平均等级分
- 各评级策略的可用样本数量

同分对局单独处理。

## 14.4 Time Control Distribution

按照实际 time_control 统计：

- 对局数量
- 样本数量
- 棋手数量
- W/D/L
- 平均等级分
- 和棋率

不得仅统计少数主流时控。

## 14.5 Player Contribution Distribution

统计：

- 每个棋手原始对局数量
- 每个棋手有效训练样本数量
- Mean
- Median
- P75
- P90
- P95
- P99
- Maximum

额外报告：

- Top 1 玩家样本占比
- Top 10 玩家样本占比
- Top 100 玩家样本占比
- Top 1% 玩家样本占比
- Top 5% 玩家样本占比

用于判断少量超高活跃账号是否主导训练数据。

只报告。

暂不进行贡献限制。

## 14.6 Window Quality

逐项统计无法生成样本的原因：

- insufficient_history
- missing_player_rating
- missing_opponent_rating
- missing_start_time
- invalid_result
- invalid_time_control
- archive_gap
- duplicate_game
- overlapping_game
- ambiguous_timestamp
- account_identity_conflict
- metadata_conflict
- outside_target_period
- other

确保每条被排除记录有可追溯的原因。

---

# 15. 自动质量验证

在正式训练包发布前实现自动检查。

至少包括以下测试。

## 15.1 数据完整性

- game_id 全局正确去重。
- player_id 映射一致。
- 双方视角结果互为正确映射。
- W/D/L 编码正确。
- 不存在非法数值。
- 不存在 NaN。
- 不存在 Infinity。
- 每个样本特征维度为 [16, 7]。
- 标签只包含 0、1、2。
- 训练包样本数量与统计报告一致。

## 15.2 时间完整性

- 15 盘历史严格早于目标开局。
- 历史内部时间顺序正确。
- 目标局不在历史窗口内。
- 没有重复历史局。
- 没有跨越已知缺失档案伪造连续历史。
- 本人等级分来源早于目标开局。

## 15.3 特征完整性

对随机抽取的样本逐项重新计算：

- historical_elo_diff
- historical_elo_mean
- target_elo_diff
- target_elo_mean
- historical_result_one_hot
- target_result_mask
- base_seconds
- increment_seconds

检查与训练包实际内容完全一致。

第 16 个 Token 的 W/D/L 必须全部为零。

使用模拟数据验证以下结果：

当目标局本人的赛后等级分发生改变时，目标局输入不得改变。

当目标局标签发生改变，但所有输入来源字段固定时，模型输入不得改变。

明确记录训练阶段唯一批准的赛后评级近似字段为 target_opponent_rating_post。

## 15.4 数据集切分检查

- Development Training 与 Validation 目标 game_id 交集为零。
- Development Training 与 Test 目标 game_id 交集为零。
- Validation 与 Test 目标 game_id 交集为零。
- 同一目标局两个视角不能被分配到不同集合。
- 任何 2026 年目标数据不得进入训练集。
- 标准化统计量只能来源于对应训练区间。
- 正式验证与测试不允许读取任何当前局赛后等级分。

历史窗口可以包含更早时间段中已经结束的对局。

不应错误地将合法的历史上下文重叠判断为数据泄露。

## 15.5 可复现性检查

相同的：

- 原始数据快照
- 数据版本
- 配置
- seed
- Git commit

应当产生一致的游戏 ID 集合、样本顺序、窗口索引及数据内容。

保存：

- 数据集指纹
- 配置指纹
- 文件校验值
- 样本数量
- 代码版本
- 构建时间

---

# 16. 本地和远端执行策略

当前远端：

~/game_predictor

环境：

conda activate predictor

已知主机 CUDA 编号与 nvidia-smi 编号顺序不同。

严格保留现有的 GPU UUID 白名单和设备名称验证。

只允许后续训练使用指定的四张 V100。

禁止使用 GTX 750。

本轮数据采集与清洗使用 CPU、RAM 和磁盘即可，无需占用 GPU。

当前已知本地与远端的 SSH 大文件传输存在问题。

该问题不能阻塞全量数据采集。

请根据实际机器条件自主选择更合理的运行位置。

优先检查：

- 本地剩余磁盘空间
- 远端剩余磁盘空间
- 本地访问 Chess.com PubAPI 的可行性
- 远端访问 Chess.com PubAPI 的可行性
- 已有 500 账号数据所在位置
- 跨主机传输的成本和稳定性

优先复用本地已经存在的有效数据。

如果远端可稳定访问 API，可以安排远端负责尚未下载的互斥账号分片。

必须保证：

- 同一账号月份不会重复采集。
- 两台机器的任务清单明确互斥。
- 不能使用多台机器规避 API 限流。
- 数据格式与时间边界完全一致。
- 任务完成后可以通过 Manifest 合并。

不要修改或重启远端 SSH、Tailscale、网络服务或系统防火墙。

不要修改其他项目的环境。

不要输出 docs/machine.md 中的私人信息。

远端传输恢复后，优先考虑只传输训练需要的紧凑数据包、索引和配置文件。

不要求将所有原始 PGN 档案完整复制到远端才能开始后续训练。

---

# 17. 工程入口与后台执行

为本项目建立统一、可复用的命令行入口。

优先适配现有程序，提供功能等价的以下命令：

python -m data_processing.development.pipeline collect

python -m data_processing.development.pipeline resume

python -m data_processing.development.pipeline status

python -m data_processing.development.pipeline validate

python -m data_processing.development.pipeline index

python -m data_processing.development.pipeline build-windows

python -m data_processing.development.pipeline pack

python -m data_processing.development.pipeline report

python -m data_processing.development.pipeline verify

python -m data_processing.development.pipeline all

提供统一配置文件，例如：

configs/data/development_v2.json

至少支持以下参数：

dataset_version: blitz_wdl_v2
seed: 42

history_length: 15
sequence_length: 16
input_features: 7
num_classes: 3

target_usable_games: 5000000
initial_cohort_size: 4858
expansion_batch_size: 500
finish_frozen_cohort: true

archive_start: "2024-01-01"
archive_end_exclusive: "2026-01-01"

train_start: "2025-01-01"
train_end_exclusive: "2025-11-01"

validation_start: "2025-11-01"
validation_end_exclusive: "2026-01-01"

rules: chess
time_class: blitz

train_rating_policy: mixed_rating_proxy_v1
validation_rating_policy: lagged_both_v1

allow_recursive_training_opponent_fetch: false
allow_unrated_history: true
allow_unrated_targets: true

high_elo_threshold: 2300
exponential_doubling_interval: 500

resume: true
verify_cache: true
write_progress: true
progress_interval_seconds: 60

原配置中已经存在且合理的参数予以保留。

同时提供：

run_dataset.sh

status_dataset.sh

resume_dataset.sh

verify_dataset.sh

所有脚本必须从项目根目录直接调用。

具备明确的错误退出状态。

长时间任务使用 tmux 或当前机器可用的可靠后台运行方式。

防止终端断开导致整个任务中止。

增加进程锁，避免同一流水线被重复启动。

---

# 18. 文档更新

新增或更新：

docs/Blitz_WDL_150K_v2.0.md

README.md

docs/data_schema.md

docs/rating_policy.md

docs/dataset_pipeline.md

reports/dataset-v2-summary.md

文档必须明确说明：

- 研究目标
- 模型参数量
- 为什么选择约 500 万有效独立对局
- 棋手采集策略
- 全部时间边界
- 滑动窗口定义
- 第 16 个 Token 的特殊处理
- 双方历史与当前评级字段来源
- 训练评级近似方案
- 训练阶段存在的标签相关评级误差
- 正式验证与测试的严格赛前评级要求
- 四组实验设计
- 数据集目录
- 数据字段
- 命令行入口
- 断点恢复方法
- 数据校验方法
- 后续 GPU 训练接口

更新旧手册中与现有方案冲突的内容，保留版本变更记录。

使一名从未参与过此前讨论的工程师，仅通过阅读当前仓库文档即可完成数据构建和后续训练。

---

# 19. Git 管理

执行过程中按合理阶段提交 Git。

建议提交结构：

1. feat: implement full cohort resumable archive collection

2. feat: implement mixed rating proxy and chronological windows

3. feat: implement dataset packing and scaling subset indexes

4. test: add temporal integrity and feature validation

5. feat: add dataset distribution and rating bias reports

6. docs: update Blitz WDL 150K dataset specification v2

根据实际代码变更合理合并或调整。

提交前检查：

- git status
- git diff
- 自动化测试
- 大文件
- 私人配置
- 敏感信息
- 不应版本控制的数据

确保 .gitignore 包含原始数据、训练包、数据库、临时缓存和机器配置。

不得覆盖用户已有的未提交修改。

---

# 20. 最终验收标准

以下条件必须明确验证。

## A. 采集完成

- 已有 500 个账号数据全部复用或明确记录异常。
- 所有 4858 个候选账号已完成处理。
- 所有可用月份均已下载或记录明确失败原因。
- 自动断点续传已经实际测试。
- 没有不必要的大规模训练对手补抓。

## B. 数据构建完成

- 已建立全局独立对局索引。
- 已建立每位核心棋手的有序历史。
- 已完成 16 格滑动窗口。
- 已实现 mixed_rating_proxy_v1。
- 已完成 W/D/L 标签生成。
- 已核验全部特征定义。
- 已生成训练和验证数据包。

## C. 数据数量

- 目标为至少 5,000,000 个有效独立 2025 年目标对局。
- 独立对局数与棋手视角样本数分开统计。
- 2024 年预热数据不计入目标。
- 已生成所有可用的 Scaling Experiment 索引。
- 已统计 2300+ 训练样本数。
- 已生成四组训练权重统计。

如第一批账号数量不足，继续自动扩充，直至达到目标或遇到真实不可解决的外部限制。

不得通过重复样本、复制视角或复制数据文件虚增数量。

## D. 工程质量

- 自动化测试通过。
- 数据完整性检查通过。
- 时间顺序检查通过。
- 训练与验证切分检查通过。
- 无非法数值。
- 所有训练文件可由现有训练程序读取。
- 实际运行一次 CPU DataLoader Smoke Test。
- 实际读取多个 Batch 检查 shape、label、weight。
- 实际运行一次模型前向传播与 loss 计算的离线兼容性测试。
- 不启动正式 GPU 训练。

## E. 最终报告

完成后向我提供：

1. 实际 Git commit。
2. 实际运行机器。
3. 采集账号总数及成功数量。
4. 实际 API 请求数量。
5. 总耗时。
6. 实际平均请求速度。
7. 原始数据占用空间。
8. 索引数据占用空间。
9. 最终训练包占用空间。
10. 独立原始对局数量。
11. 独立有效目标对局数量。
12. 最终模型样本数量。
13. 训练、验证、全年重训的数据规模。
14. W/D/L 分布。
15. 等级分分布。
16. 2300+ 样本数量。
17. 四组实验权重及 ESS。
18. 评级代理误差审计结果。
19. 数据清洗排除原因。
20. 所有测试结果。
21. 数据目录和报告目录。
22. 后续四卡训练的实际启动命令。
23. 仍然存在的限制及风险。

所有数字必须来自真实执行结果。

未完成的工作不得写成已经完成。

---

# 21. 立即执行

本次任务已经获得明确授权：

- 修改现有数据工程代码。
- 扩充现有训练数据集。
- 复用已有的 500 账号数据。
- 直接采集剩余候选账号。
- 处理完整 4858 人名单。
- 必要时自动扩充额外候选名单。
- 使用 mixed_rating_proxy_v1 训练评级近似方案。
- 执行完整的数据清洗和特征工程。
- 生成至少 500 万有效独立目标对局的数据集。
- 构建四组训练实验所需的数据接口。
- 进行数据质量验证。
- 更新项目文档。
- 在本地 Git 提交代码。

请按以下优先级实际推进：

P0. 核对已有数据、运行环境和磁盘容量。

P1. 尽快启动正式全量数据采集，使下载任务在后台持续运行。

P2. 在下载进行期间，并行完成本地数据处理、滑动窗口、评级代理和训练包代码。

P3. 持续处理已经下载的数据，自动生成有效样本统计。

P4. 完成全量数据集、质量验证、统计报告和 Git 提交。

不要等待所有文件下载完毕才开始编写清洗代码。

不要因为数据采集预计需要一天以上，就停止其他独立工程工作。

不需要再向我确认是否进行下一批试抓。

不需要再向我确认是否使用对手赛后等级分作为训练近似。

不需要再向我确认是否扩充至 500 万盘。

不要擅自修改已经确定的模型输入架构。

不要启动四组正式模型训练。

如果采集需要长时间后台运行，在启动后必须实际核验进程、日志和新增数据文件，向我报告以下真实信息：

- 运行主机
- PID 或 tmux session
- 当前采集进度
- 当前下载速度
- 预计剩余时间
- 日志路径
- 数据存储目录
- 查看进度命令
- 断点恢复命令

然后继续执行所有可以独立完成的工程任务。

请现在直接开始执行。
