# 部署配置（当前最强组合）

> 最后更新：2026-12-14 15:50
> 所有 `±x Elo` / 得分率都来自对 **ruler（advanced 固定深度 3）** 的门禁，
> 协议：每步 0.5s、每轮 100 局、seed 88、random-opening 4。

## 一句话

**策略网 `policy_r4` 当先验 + 价值网 `value_v4` 当叶子 + 送子护栏开 + 先验温度 2.0 + 终局封死开。**

## 启动命令

```powershell
cd D:\PycharmProjects\the-Kingdom
$root = (Get-Location).Path

$env:KINGDOM_PRIOR_SOURCE  = "cnn"
$env:KINGDOM_CNN_MODEL     = Join-Path $root "cnn\runs\policy_r4\best_model.pt"
$env:KINGDOM_VALUE_SOURCE  = "cnn"
$env:KINGDOM_VALUE_MODEL   = Join-Path $root "cnn\runs\value_v4\best_value.pt"
$env:KINGDOM_SUICIDE_GUARD = "1"
$env:KINGDOM_PRIOR_TEMP    = "2"
$env:KINGDOM_TERMINAL_CAP  = "1"

python main.py
```

**GUI 里 AI 必须选「蒙特卡洛AI」。** 选「CNN AI」会走到 `cnn/ai.py`
（另一条只有 1~2 手前瞻、没有 MCTS、没有价值网的独立分支）。

## 环境变量：含义（表 1）与设置依据（表 2）

> 表 1 回答「它是什么、不设时是什么、现在是什么、管哪一段逻辑」；
> 表 2 回答「为什么偏偏设成这个值」，依据都落到可复查的出处（代码行 / 回归测试 / 训练产物 / 本文门禁表）。
> 所有变量在**进程启动时读一次**（模块级常量），改完必须重启；取值非法多数是**直接报错**，而不是静默回退。

### 表 1 · 含义与取值

| 变量 | 含义（通俗但严谨） | 代码默认 | 当前取值 | 作用（影响哪一段逻辑） |
|---|---|---|---|---|
| `KINGDOM_PRIOR_SOURCE` | 决定 MCTS 的**先验**从哪来。先验 = 每展开一个新节点时，先给每个候选走法一个“大概有多好”的概率，用来决定先试哪一手。`heuristic` = 用代码里的手写打分（堵住黑王走法越多越好、会被跳吃的扣分）；`cnn` = 用训练好的策略网络直接输出概率分布。 | `heuristic` | `cnn` | 只有设成 `cnn` 才会读 `KINGDOM_CNN_MODEL` 并 import torch（`ai_mcts_heuristics.py:46-48,253-254`）；写成别的值 → 启动即 `ValueError`。 |
| `KINGDOM_CNN_MODEL` | 策略网的权重文件（`.pt`）路径。网络层数 / 通道数等结构从 checkpoint 里推断，不在代码里写死，所以 3 层、5 层、10 层的权重都能直接加载。 | `cnn/runs/masked5/best_model.pt` | `cnn/runs/policy_r4/best_model.pt` | 指到哪个网络，先验就来自哪个网络；文件不存在 → 启动即 `FileNotFoundError`（`mcts_prior_cnn.py:31-37`）。同一变量也被「CNN AI」那条分支当权重用，且界面里手填的路径优先（`cnn/ai.py:24,53-74`）。 |
| `KINGDOM_VALUE_SOURCE` | 叶子估值的来源。搜索走到叶子时需要一个分数：`heuristic` = 先跑 3 手 rollout，再用 `mcts_eval` 手写评估打分；`cnn` = 直接问价值网要一个标量。 | `cnn` | `cnn` | 决定叶子上跑不跑 rollout（`ai_mcts.py:50-53,251`）。默认本来就是 `cnn`，这里显式写出只为可读、并防止被 shell 里残留的旧值干扰。 |
| `KINGDOM_VALUE_MODEL` | 价值网的权重路径（同样是 `.pt`，结构从 checkpoint 推断）。 | `cnn/runs/value_v2/best_value.pt` | `cnn/runs/value_v4/best_value.pt` | 决定叶子估值用哪个网络；文件缺失 → 启动即 `FileNotFoundError`（`mcts_value_cnn.py:30-36`）。 |
| `KINGDOM_SUICIDE_GUARD` | 白方「送子」护栏的总开关。白方的任务是堵死黑王，落子本身不图便宜；但落到「下一步就会被黑王跳吃」的点上，等于白送一颗子（黑方赢只要 11 颗）。 | `1`（开） | `1`（开） | 开：把命中送子的走法先验乘 0.02 后重新归一化，等于把它排到搜索队列最后（`ai_mcts_heuristics.py:134-135,163-183`）；`0/false/no/off` 关闭，回到旧行为供 A/B 用。只对白方生效——`suicide_points()` 对黑方直接返回空集。 |
| `KINGDOM_SUICIDE_FACTOR` | 护栏强度，取值 0~1：`0` = 完全禁止（概率清零），`1` = 等于关闭。 | `0.02` | 未设（= `0.02`） | 命中送子的走法，先验概率乘这个系数再归一化（`ai_mcts_heuristics.py:138-148`）。越界值被截到 `[0,1]`，非数字回落默认，**不报错**。 |
| `KINGDOM_PRIOR_TEMP` | 策略网先验的「降温」温度 T：`p ∝ p^(1/T)`。策略网输出的概率往往太尖，首选一手会吃掉绝大多数模拟预算，搜索就退化成「给网络的首选盖章」。 | `2.0` | `2`（与默认相同，显式写出） | `T>1` 把先验拉平，让第二、第三候选也能分到模拟次数；`T≤1` 时原样返回（`ai_mcts_heuristics.py:210-236`）。只对 CNN 先验有效——手写先验用的是另一个 `MCTS_PRIOR_TEMP`（12.0，那是“分值→概率”的单位换算）。`≤0` → 启动即 `ValueError`。 |
| `KINGDOM_TERMINAL_CAP` | 终局封死开关。已经判和 / 判胜的局面不应该再被搜索继续展开——展开的越深，越会把「和棋」当成「我大优」。 | `1`（开） | `1`（开） | 开：`child_untried()` 在局面已终局时返回空表，该子节点退化成叶子，由 `rollout()→terminal()` 给出精确的 `±1 / 0.5`（`ai_mcts.py:149-175`）；`0` 回退到「越过终局继续搜」的旧行为。 |

### 表 2 · 为什么这么设

| 变量 | 当前取值的依据 |
|---|---|
| `KINGDOM_PRIOR_SOURCE=cnn` | 本轮棋力提升全部来自「策略网当先验」这一条：门禁总分 0.5875（C3，r2 先验）→ 0.6950（E，r4 先验），同批逐局配对 +0.1075、`McNemar p=0.0003`（见下「门禁成绩」）。注意代码默认是 `heuristic`，**忘了设不会报错**，只会安静地用回手写先验——所以这一行必须显式写。 |
| `KINGDOM_CNN_MODEL=policy_r4` | ① 门禁（决定性）：r4 vs r2 **同批配对** +0.1075 得分率，`p=0.0003`，约 +82 Elo。② 血统：r4 是在 r2 上用 `r3`（修好引擎、800 模拟/手采样）微调得到，`cnn/runs/policy_r4/metrics.json` 记着 `dirs=cnn/runs/selfplay/r3`、`init_from=policy_r2`、`val_ratio=0.15` 按局切验证集。③ 训练指标：同一验证集上 `val_ce` 2.228，r2 基线 2.516。**但要说清**：r4 的 `val_mass`（0.235）反而低于 r2（0.337），说明它把概率摊得更开、更贴合软标签分布，而不是更尖——所以判据只能是门禁配对，不能只看训练集指标。默认的 `masked5` 是更早的纯监督权重，没有经过自对弈数据。 |
| `KINGDOM_VALUE_SOURCE=cnn` | `ai_mcts.py:45-49` 写明「默认 `'cnn'`，因为实验要求接入价值网络」，所以这一行只是把默认值显式化；实际作用是叶子上不再跑 3 手 rollout，省时且评估口径统一。**没有**做过「价值网 vs 3 手 rollout」的独立门禁 A/B，它属于实验设计前提，不是实测结论。 |
| `KINGDOM_VALUE_MODEL=value_v4` | v5 在**同一验证集**上更差：`cnn/runs/value_v5_smoke/metrics.json` 里 v5 为 `val_acc 0.524 / val_brier_v 0.257`，而 v4 基线为 `0.678 / 0.198`；v5 还只是在 `r1_a/b/c` 清洗后的小样本上重训（`train_positions 3428`），过拟合风险高，故弃用。**两处偏差须知**：a) `cnn/eval_value.py` 开头自陈 v4 的训练集里就含 `r1_a/b/c` 的 SGF，这种比较对 v4 有利；b) 因此「v4 最好」应读作「目前没在干净数据上被明显打败」，`value_v6` 之类值得按同一口径重测。 |
| `KINGDOM_SUICIDE_GUARD=1` | ① 缺陷测量（`ai_mcts_heuristics.py:123-129`，对 ruler 200 局）：执白**输**的 30 局里，25.9% 的落子放下就能被吃，执白**赢**的 29 局只有 4.6%；且输局 100% 都存在安全落点。平均每局白送 3.5 颗，而黑方赢只需 11 颗——这是最大的一处白白流血。② 成因：手写先验本来有「可被吃 → -30」的惩罚，但切到 `PRIOR_SOURCE=cnn` 后这条完全不生效，所以护栏对**任何来源的先验**统一降权。③ 效果：白方负局 23 → 9（200 局）。此项与 T2、终局补丁是打包一起测的，单独归因有限（见「注意事项 1」）。 |
| `KINGDOM_SUICIDE_FACTOR` 不设（`0.02`） | 0.02 把命中项的概率打掉约 98%，在有限模拟数（门禁 800、GUI 数千）下等价于排到最后，但仍是**软**惩罚而非硬禁止：`apply_suicide_guard()` 注明极端局面下「全部走法都送子」时，乘完再归一化等于没变，不会把分布抹平。既然 0.02 已落在效果饱和区，就没有为它单独开实验调参。 |
| `KINGDOM_PRIOR_TEMP=2` | ① 动机（`ai_mcts_heuristics.py:201-209`）：`T=1` 时根节点首选吃掉 88%~98% 的访问，第二三名只剩 32 次模拟（手写先验是 176 次），搜索实际上只是在盖章。② 门禁（对 ruler 200 局，护栏 + 终局补丁固定，唯一变量是温度）：`T=1` 白 25 胜 9 负 66 和（得分 0.580）→ `T=2` 白 48 胜 18 负 34 和（0.650），胜局翻倍、和棋腰斩。③ 因此代码默认已从 1.0 改为 2.0，这里写 `2` 只为可读与防环境残留。**文档债**：`ai_mcts_heuristics.priors()` 的 docstring 仍写着「默认 1.0」，以第 210 行代码为准。 |
| `KINGDOM_TERMINAL_CAP=1` | ① 回归测试 `tests/test_terminal_nodes.py`（4 条，`python tests/test_terminal_nodes.py` 直接可跑）：`test_threefold_repetition_is_draw` 锁规则侧「三次重复判和（`winner=None`）」；`test_child_untried_normal_and_terminal` 锁「非终局返回走法 / 终局返回空表」；`test_child_untried_capture_win` 锁「吃满 11 子」这类单调终局行为不变；`test_search_caps_terminal_child` 锁真实搜索里「判和那一手必须退化成叶子，且 Q 精确等于 0.5」。② 为什么必修：三次重复是**非单调**终局（指纹含盘面/行棋方/预备子/吃子数），旧实现越过判和继续展开，实测把 0.5 算成 `Q=0.884`、访问量占 1856/3000（`ai_mcts.py:159-175`）。③ **已知副作用**：修好后执黑对 ruler 从 0.56 掉到 0.42（200 局，`p≈0.18` 不显著），推断是「价值网高估自己 + 不再求和 → 该和的局面硬打被围死」。④ 原表记的「+0.06（p=0.0005）」来自「护栏 + T2 + 补丁」的**打包**配对，不能单独记在补丁头上。保留开关只为对照，默认开是因为它是**正确性修复**（判和就该是 0.5）。 |

> 归因规则：任何单个变量想进默认值，都得走「同批并发 + 逐局配对」。
> 跨批次比绝对分会被 0.5s 时间预算下的模拟数波动骗到（见「注意事项 1」）。
> 另有 `KINGDOM_QIPU_DIR`（`dataset.py:323`）只服务数据/训练链路，不属于本部署配置，未列入上表。

## 门禁成绩（对 ruler，每臂 200 局）

| 配置 | 执白得分 | 执黑得分 | **总得分率** | 和棋率 |
|---|---|---|---|---|
| gate_3（12-13，无补丁/无护栏/T1，r2 先验） | 0.495 | 0.560 | 0.5275 | 57.5% |
| C3（护栏+T2+补丁，**r2** 先验） | 0.645 | 0.530 | 0.5875 | 47.5% |
| **E（护栏+T2+补丁，`policy_r4` 先验）** | **0.765** | **0.625** | **0.6950** | **35.0%** |

**E vs C3 同批逐局配对**：E 更好 70 局 / C3 更好 33 局，+0.1075，`McNemar p=0.0003`，约 **+82 Elo**。

## 三条必须知道的注意事项

1. **门禁有 ±6 分的跑批波动。** 同一配置跑两次：C2 = 0.6525、C3 = 0.5875。
   原因：0.5s 时间预算 + 并发让每手模拟数动态浮动。
   **所以跨批次不能直接比绝对分，必须同一次运行内配对比较。**
2. **GUI 的 MCTS 是 2.0 秒/手**（`gui.py: AI_BASE_TIME['mcts'] = 2.0`），
   比门禁的 0.5 秒强很多——门禁分数是保守下限。
3. **数据血统**：
   - `r1`（402 局）、`r2`（100 局）：**带伤引擎**产出（缺送子护栏），标签里含“送子是对的”。
   - `r3`（约 200 局）：修好后的引擎产出（护栏+补丁+T2，800 模拟/手），用它训出了 `policy_r4`。

## 回退方式

| 想回到 | 设置 |
|---|---|
| 完全旧行为（无护栏 / 只给首选盖章 / 终局越界搜索） | `GUARD=0`、`PRIOR_TEMP=1`、`TERMINAL_CAP=0` |
| 用 r2 当先验 | `KINGDOM_CNN_MODEL=...\policy_r2\best_model.pt` |
| 用价值网 v5 | 不要，它在干净测试集上比 v4 差 |

## 相关代码位置

| 文件 | 内容 |
|---|---|
| `ai_mcts.py` | PUCT 搜索；`child_untried()` 终局封死；`TERMINAL_CAP_ENABLED` 开关 |
| `ai_mcts_heuristics.py` | 先验（手写 / 策略网）；送子护栏 `apply_suicide_guard()`；`CNN_PRIOR_TEMP` |
| `mcts_prior_cnn.py` | 策略网权重加载（`KINGDOM_CNN_MODEL`） |
| `mcts_value_cnn.py` | 价值网权重加载（`KINGDOM_VALUE_MODEL`） |
| `self_play.py` | 自对弈采样器（产出 π / z） |
| `cnn/train_policy_sp.py` | π 软标签训练（`--val-ratio` 按局切验证集） |
| `cnn/arena_policy.py` | 纯策略对打（10 秒出结果，带对照组） |
| `evaluate.py` | 门禁（固定尺子棋力表） |
| `tests/test_terminal_nodes.py` | 终局封死的回归测试（4 条） |

## 下次迭代的顺序

1. 用 `policy_r4` 当先验重新采样 → `r4data`（这次不再需要清洗）；
2. `python cnn/train_policy_sp.py --dirs cnn/runs/selfplay/r4data --val-ratio 0.15 --out-dir cnn/runs/policy_r5`；
3. `python cnn/arena_policy.py --a ...policy_r5... --b ...policy_r4... --games 200`（先看学生能否超过老师）；
4. 门禁：r5 先验 vs r4 先验，**两臂必须同批并发**，用逐局配对判定。
