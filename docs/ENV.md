# 环境与配置说明（ENV.md）

> 最后更新：2026-12-17
> 本文档只记录**运行环境、默认对局配置、全部环境变量**的含义与修改方式。
> 说明：所有 `KINGDOM_*` 环境变量都是在**程序启动（模块导入）时读取一次**，修改后必须重启程序才生效。
> 在 PowerShell 中 `$env:XXX = "..."` 只对**当前窗口**有效；需要长期生效用文末的永久设置命令（新开终端才生效）。
> 以下命令均假设当前目录为工程根目录 `D:\PycharmProjects\the-Kingdom`。

---

## 一、总体环境

### 1. 软硬件环境（当前开发机）

   操作系统：Windows 11
   Python：3.13.7（C:\Users\lqb\AppData\Local\Programs\Python\Python313\python.exe）
   PyTorch：2.6.0+cu124（CUDA 12.4，torch.cuda.is_available() = True）
   CPU：Intel Core i7-14700HX（20 核 28 线程）
   GPU：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存）
   内存：15.7 GB
   其他依赖：tkinter（GUI）、numpy、matplotlib（训练画图，可选）

### 2. 启动方式

   在工程根目录执行：
       python main.py

   GUI 中「CNN AI」分支和「蒙特卡洛AI」分支都可能用到 PyTorch 与 CNN 权重；
   权重文件不入库（见 .gitignore），缺失时程序会直接报 FileNotFoundError，不会静默回退。

### 3. 对局默认配置（写死在代码里，不是环境变量）

   每方总限时：40 分钟（2400 秒）
       定义位置：goboard_slow.py 第 7 行 PLAYER_TIME_LIMIT = 40 * 60
       范围限制：1 ~ 600 分钟（matchconfig.py 第 48、51 行）

   每方单步限时：60 秒（0 = 不限）
       定义位置：goboard_slow.py 第 10 行 MOVE_TIME_LIMIT = 60
       范围限制：0 ~ 3600 秒（matchconfig.py 第 49、52 行）

   同一局面重复判和：第 3 次出现判和（可设 0 ~ 5，0 = 不判重复和）
       定义位置：goboard_slow.py 第 20、21 行 DEFAULT_REPEAT_LIMIT = 3、MAX_REPEAT_LIMIT = 5

   胜负规则：
       白方胜：黑方无任何合法走法（被困死）
       黑方胜：吃掉 11 颗白子（WHITE_CAPTURES_TO_WIN = 11）
       旧规则（默认关闭）：“连续 100 手黑方无吃子且黑方仍可走子 → 黑胜”（NO_CAPTURE_PLY_LIMIT = 100）；
           默认 NO_CAPTURE_IS_WIN = False，不判终局，需要复现旧行为时设置 KINGDOM_NO_CAPTURE_WIN=1

   初始棋子：
       白方共 23 子（盘面 8 子 + 预备 15 子）（goboard_slow.py 第 16、17 行）

   默认 AI 难度：高级（matchconfig.py 第 50 行 DEFAULT_DIFFICULTY = "高级"）

### 4. AI 思考时间上限（写死在代码里，不是环境变量）

   GUI 中每方每手的默认思考时间上限（还会被单步限时和总限时进一步压缩）
       定义位置：gui.py 第 32 ~ 36 行 AI_BASE_TIME
       beginner（初级）：0.2 秒
       advanced（高级）：4.0 秒
       mcts（蒙特卡洛）：2.0 秒
       cnn_basic（CNN 初级）：0.4 秒
       cnn_advanced（CNN 高级）：1.2 秒
       cnn_master（CNN 专家）：2.5 秒

   各 AI 模块自身的默认时限：
       深度搜索：SEARCH_TIME_LIMIT = 4.0 秒，SEARCH_MAX_DEPTH = 18（ai_advanced.py 第 31、32 行）
       MCTS：MCTS_TIME_LIMIT = 2.0 秒（ai_mcts.py 第 32 行）
       CNN AI 三档（cnn/ai.py 第 39 ~ 41 行 CNN_LEVELS）：
           cnn_basic：候选宽度 1，前瞻 1 层，最长 0.5 秒
           cnn_advanced：候选宽度 4，前瞻 1 层，最长 1.5 秒
           cnn_master：候选宽度 8，前瞻 2 层，最长 3.0 秒
           三档对手权重均为 opponent_weight = 0.6

   说明：以上数值不是环境变量，要修改请直接用编辑器修改对应文件后重新运行程序。
   如果只是想在不改代码的情况下做对比实验，优先使用下面的环境变量开关。

---

## 二、环境变量（共 10 个）

本工程实际读取的环境变量全部为 `KINGDOM_` 前缀，清单如下：

   KINGDOM_PRIOR_SOURCE
   KINGDOM_CNN_MODEL
   KINGDOM_VALUE_SOURCE
   KINGDOM_VALUE_MODEL
   KINGDOM_SUICIDE_GUARD
   KINGDOM_SUICIDE_FACTOR
   KINGDOM_PRIOR_TEMP
   KINGDOM_TERMINAL_CAP
   KINGDOM_NO_CAPTURE_WIN
   KINGDOM_QIPU_DIR

---

### KINGDOM_PRIOR_SOURCE

    含义：
        控制 MCTS 的「走法先验」从哪里来。先验是指：MCTS 每展开一个新节点时，
        先给每个候选走法一个“有多好”的概率，用来决定先搜索哪一手（影响 PUCT 公式中的 P，以及渐增加宽的展开顺序）。
        heuristic：使用 ai_mcts_heuristics.py 中手写的启发式打分（白方堵气收益、黑方吃子/自由度等），经 softmax 变成概率。
        cnn：使用训练好的策略网络输出概率（mcts_prior_cnn.cnn_priors），此时才会延迟导入 torch 并读取 KINGDOM_CNN_MODEL。
        若填了 heuristic / cnn 以外的值，程序启动即抛出 ValueError，不会静默回退。
        只影响 MCTS（gui 中「蒙特卡洛AI」），不影响深度搜索 AI（高级/初级）。
        相关代码：ai_mcts_heuristics.py 第 46 ~ 48 行、priors()。

    默认值：
        heuristic

    可选值：
        heuristic / cnn

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_PRIOR_SOURCE = "cnn"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_PRIOR_SOURCE

    永久生效（写入用户环境变量，新开终端后生效）：
        [Environment]::SetEnvironmentVariable("KINGDOM_PRIOR_SOURCE", "cnn", "User")
    删除永久设置：
        [Environment]::SetEnvironmentVariable("KINGDOM_PRIOR_SOURCE", $null, "User")

---

### KINGDOM_CNN_MODEL

    含义：
        策略网络权重文件（.pt）的路径。此变量会被两处读取，请注意两处默认路径不同：
        1）MCTS 先验（当 KINGDOM_PRIOR_SOURCE=cnn 时）：
           由 mcts_prior_cnn.py 读取，未设置时默认使用 cnn/runs/masked5/best_model.pt；
           路径不存在直接抛 FileNotFoundError（fail-fast，不静默回退到手写先验）。
           相对路径按当前工作目录解析，建议写绝对路径。
        2）GUI 中的「CNN AI」分支（cnn/ai.py）：
           优先级为：设置界面里手填的路径 > 环境变量 KINGDOM_CNN_MODEL > 默认候选路径；
           相对路径按工程根目录解析；
           默认候选顺序依次为：
               cnn/runs/masked/best_model.pt
               cnn/runs/best_model.pt
               cnn/runs/masked/last_model.pt
           找不到时会给出 FileNotFoundError，并提示先运行 python cnn/train.py。
        网络层数 / 通道数等结构从 checkpoint 的形状自动推断，无需改代码。

    默认值：
        MCTS 先验路径：cnn/runs/masked5/best_model.pt
        CNN AI 路径：按 cnn/runs/masked/best_model.pt → cnn/runs/best_model.pt → cnn/runs/masked/last_model.pt 依次查找

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_CNN_MODEL = "D:\PycharmProjects\the-Kingdom\cnn\runs\policy_r4\best_model.pt"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_CNN_MODEL

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_CNN_MODEL", "D:\PycharmProjects\the-Kingdom\cnn\runs\policy_r4\best_model.pt", "User")

---

### KINGDOM_VALUE_SOURCE

    含义：
        控制 MCTS 搜索到叶子节点时，局面估值的来源。
        heuristic：叶子先做 3 手截断 rollout，再用 mcts_eval.py 手写评估函数打分（接入价值网络前的旧行为）。
        cnn：叶子直接调用训练好的价值网络，输出当前行棋方视角的标量 v ∈ [-1, 1]（P(win) - P(loss)，和棋计 0），
             此时才延迟导入 torch 并读取 KINGDOM_VALUE_MODEL。
        填 heuristic / cnn 以外的值，程序启动即抛出 ValueError。
        只影响 MCTS，不影响深度搜索 AI。
        相关代码：ai_mcts.py 第 50 ~ 53 行。

    默认值：
        cnn

    可选值：
        heuristic / cnn

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_VALUE_SOURCE = "heuristic"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_VALUE_SOURCE

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_VALUE_SOURCE", "cnn", "User")

---

### KINGDOM_VALUE_MODEL

    含义：
        价值网络权重文件（.pt）的路径，仅在 KINGDOM_VALUE_SOURCE=cnn 时才会被读取。
        未设置时默认使用 cnn/runs/value_v2/best_value.pt；
        路径不存在直接抛 FileNotFoundError（fail-fast，不静默回退到 3 手 rollout）。
        相对路径按当前工作目录解析，建议写绝对路径。
        网络结构从 checkpoint 推断，输出类别数必须是 NUM_VALUE_CLASSES，否则报错。
        相关代码：mcts_value_cnn.py 第 20 ~ 36 行。

    默认值：
        cnn/runs/value_v2/best_value.pt

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_VALUE_MODEL = "D:\PycharmProjects\the-Kingdom\cnn\runs\value_v4\best_value.pt"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_VALUE_MODEL

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_VALUE_MODEL", "D:\PycharmProjects\the-Kingdom\cnn\runs\value_v4\best_value.pt", "User")

---

### KINGDOM_SUICIDE_GUARD

    含义：
        白方「送子护栏」的总开关。
        白方的目标是把黑王堵死，但落到“黑方下一步就能跳吃”的位置等于白送一颗子；
        开启后，无论先验来自 heuristic 还是 cnn，都会把这类“送子走法”的先验概率
        乘以 KINGDOM_SUICIDE_FACTOR（默认 0.02），然后重新归一化，从而几乎把它们排到最后。
        只对白方生效（黑方不受影响）；若所有合法走法都是送子，归一化后等于不变；只有一个合法走法时不做处理。
        取值判定：0 / false / no / off（不区分大小写）表示关闭，其余任意值（包括 1）表示开启。
        相关代码：ai_mcts_heuristics.py 第 134 ~ 135 行、163 ~ 180 行 apply_suicide_guard()。

    默认值：
        1（开启）

    可选值：
        1 / true / yes / on（开启），0 / false / no / off（关闭）

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_SUICIDE_GUARD = "0"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_SUICIDE_GUARD

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_SUICIDE_GUARD", "1", "User")

---

### KINGDOM_SUICIDE_FACTOR

    含义：
        白方送子护栏的惩罚强度，取值 0 ~ 1：
        0 = 完全禁止（送子走法先验清零）
        1 = 等于关闭护栏
        默认 0.02 ≈ 把送子走法的先验概率压到原来的 2%。
        越界值会被截断到 [0, 1]；非数字会静默回落到默认值 0.02（不报错）。
        只有在 KINGDOM_SUICIDE_GUARD 开启时才起作用。
        相关代码：ai_mcts_heuristics.py 第 138 ~ 148 行 _factor_from_env()。

    默认值：
        0.02

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_SUICIDE_FACTOR = "0.5"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_SUICIDE_FACTOR

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_SUICIDE_FACTOR", "0.02", "User")

---

### KINGDOM_PRIOR_TEMP

    含义：
        CNN 策略先验的“降温”温度 T，按 p ∝ p^(1/T) 对先验分布做平滑：
        T > 1：把过尖的策略分布拉平，让第二、第三候选也能分到模拟次数；
        T <= 1：原样返回（不处理）。
        只对 CNN 先验（KINGDOM_PRIOR_SOURCE=cnn）有效；
        手写启发式先验使用的是另一个写死的常量 MCTS_PRIOR_TEMP = 12.0（ai_mcts_heuristics.py 第 37 行），二者互不影响。
        若值 <= 0，程序启动即抛出 ValueError；非数字也会抛 ValueError。
        相关代码：ai_mcts_heuristics.py 第 210 ~ 213 行、_flatten_prior()。

    默认值：
        2.0

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_PRIOR_TEMP = "1.0"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_PRIOR_TEMP

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_PRIOR_TEMP", "2.0", "User")

---

### KINGDOM_TERMINAL_CAP

    含义：
        MCTS「终局封死」开关。
        开启后，创建子节点时会先检查局面是否已终局：若已终局，则该子节点不再挂任何未展开走法，
        退化成叶子，由 rollout → terminal() 给出精确的 +1 / 0 / -1，避免搜索“越过”判和/判胜继续展开。
        关闭后回退到旧行为：子节点无条件挂上合法走法，搜索可能越过终局。
        取值判定：0 / false / no / off（不区分大小写）表示关闭，其余任意值表示开启。
        只影响 MCTS。
        相关代码：ai_mcts.py 第 149 ~ 150 行、159 ~ 175 行 child_untried()。

    默认值：
        1（开启）

    可选值：
        1 / true / yes / on（开启），0 / false / no / off（关闭）

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_TERMINAL_CAP = "0"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_TERMINAL_CAP

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_TERMINAL_CAP", "1", "User")

---

### KINGDOM_NO_CAPTURE_WIN

    含义：
        规则总开关：连续 100 手黑方无吃子是否判黑胜（旧规则）。
        0（默认，按实际对战规则）：不判终局，棋局继续，直到吃满 11 子 / 黑方被困 / 重复和；
            搜索（ai_mcts / ai_advanced / ds_board）、手写评估里的无吃子紧迫度、
            自对弈采样与评测统计都不再把“拖满 100 手”当成胜利。
        1：兼容旧规则——100 手无吃子且黑方仍可走子 → 黑胜（用于与旧数据/旧指标对照）。
        取值判定：1 / true / yes / on 表示开启旧规则，其余（含未设置）表示关闭。
        相关代码：goboard_slow.NO_CAPTURE_IS_WIN（唯一定义处），
            features.urgency / ds_eval / mcts_eval / ai_mcts.leaf_value /
            ai_advanced._qsearch / ds_board.game_over 统一读取该常量。

    默认值：
        0（不判无吃子 100 手黑胜）

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_NO_CAPTURE_WIN = "1"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_NO_CAPTURE_WIN

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_NO_CAPTURE_WIN", "0", "User")

---

### KINGDOM_QIPU_DIR

    含义：
        训练脚本使用的棋谱（.sgf）目录。只在训练 CNN（策略网络 cnn/train.py、价值网络 cnn/train_value.py）时被读取；
        也可以通过命令行参数 --qipu-dir 指定，命令行参数优先于环境变量。
        解析规则（cnn/dataset.py 的 default_qipu_dir，fail-fast，不静默回退到仓库内的 cleanqipu/）：
        未设置该变量且未传 --qipu-dir → 直接抛 RuntimeError，并提示设置方法；
        路径不存在或不是目录 → RuntimeError；
        目录下一个 *.sgf 都没有 → RuntimeError；
        目录必须存在且至少包含一个 .sgf 文件。
        注意：运行 GUI 对局（python main.py）时不读取此变量。

    默认值：
        未设置（没有默认目录；训练时不指定就会报错）

    修改命令（仅当前 PowerShell 窗口有效）：
        $env:KINGDOM_QIPU_DIR = "D:\PycharmProjects\the-Kingdom\cleanqipu"

    取消 / 恢复默认：
        Remove-Item Env:KINGDOM_QIPU_DIR

    永久生效：
        [Environment]::SetEnvironmentVariable("KINGDOM_QIPU_DIR", "D:\PycharmProjects\the-Kingdom\cleanqipu", "User")

---

## 三、常用组合启动示例（PowerShell，仅当前窗口有效）

   进入工程根目录后执行：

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

   注意事项：
       GUI 里要使用「蒙特卡洛AI」才会走上面这套 MCTS + CNN 先验 + 价值网配置；
       「CNN AI」是另一条独立分支，只把 KINGDOM_CNN_MODEL 当权重使用。
       若想清空以上所有临时变量，关闭当前 PowerShell 窗口即可，或逐个执行：
       Remove-Item Env:KINGDOM_PRIOR_SOURCE, Env:KINGDOM_CNN_MODEL, Env:KINGDOM_VALUE_SOURCE, Env:KINGDOM_VALUE_MODEL, Env:KINGDOM_SUICIDE_GUARD, Env:KINGDOM_PRIOR_TEMP, Env:KINGDOM_TERMINAL_CAP
