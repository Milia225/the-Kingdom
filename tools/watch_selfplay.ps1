# tools/watch_selfplay.ps1
# 盯着 self_play.py 的进度，跑完自动打印汇总。
#
# 为什么需要它：python 的 stdout 重定向到文件时是块缓冲，run.log 会长时间是空的，
# 而 manifest.jsonl 每局结束都会落盘 —— 所以用「manifest 行数」判断进度，
# 用「summary.json 是否出现」判断是否跑完（它是 run() 的最后一步）。
#
# 用法：
#   # 持续监控，跑完自动退出
#   .\tools\watch_selfplay.ps1 -Dir cnn\runs\selfplay\r2 -Total 100
#
#   # 只看一眼（打一行状态就退出），适合配合别的脚本用
#   .\tools\watch_selfplay.ps1 -Dir cnn\runs\selfplay\r2 -Total 100 -Once
#
#   # 指定进程号（不给就自动找 python 进程）
#   .\tools\watch_selfplay.ps1 -Dir cnn\runs\selfplay\r2 -Total 100 -Id 23192

param(
    [string]$Dir = "cnn\runs\selfplay\r2",
    [int]$Total = 100,
    [int]$Interval = 15,
    [int]$Id = 0,
    [switch]$Once
)

$manifest = Join-Path $Dir "manifest.jsonl"
$summary  = Join-Path $Dir "summary.json"
$errFile  = Join-Path $Dir "run.err"

function Get-Done {
    if (Test-Path $manifest) { return @(Get-Content $manifest).Count }
    return 0
}

function Get-Alive {
    if ($Id -gt 0) {
        return [bool](Get-Process -Id $Id -ErrorAction SilentlyContinue)
    }
    return [bool](Get-Process python -ErrorAction SilentlyContinue)
}

function Show-Status {
    $done = Get-Done
    $alive = Get-Alive
    $pct = 0
    if ($Total -gt 0) { $pct = [int](100 * $done / $Total) }
    $filled = [int]($pct / 5)
    $bar = ("#" * $filled) + ("." * (20 - $filled))

    $tail = ""
    $eta = ""
    if ($done -gt 0) {
        $rows = @(Get-Content $manifest | ForEach-Object { $_ | ConvertFrom-Json })
        $last = $rows[-1]
        $tail = "最近: 胜者=$($last.winner) 结束=$($last.reason) 手数=$($last.plies) 吃子=$($last.captured)"
        $avg = ($rows | Measure-Object -Property seconds -Average).Average
        $eta = "ETA $([math]::Round($avg * ($Total - $done) / 60, 1)) 分钟"
    }

    $state = "已退出"
    if ($alive) { $state = "运行中" }
    if (Test-Path $summary) { $state = "已跑完" }

    Write-Host ("[{0}] {1,3}/{2} [{3}] {4,3}%  {5}  {6}" -f `
        (Get-Date).ToString("HH:mm:ss"), $done, $Total, $bar, $pct, $state, $eta)
    if ($tail) { Write-Host "           $tail" }
    return $done
}

function Show-Errors {
    if (Test-Path $errFile) {
        $err = (Get-Content $errFile -Raw)
        if ($err -and $err.Trim().Length -gt 0) {
            Write-Host "`n--- run.err（有内容说明出过错）---" -ForegroundColor Red
            Write-Host $err
        }
    }
}

function Show-Summary {
    $s = Get-Content $summary -Raw | ConvertFrom-Json
    Write-Host "`n================ 采样完成 ================" -ForegroundColor Green
    Write-Host ("局数        : {0}" -f $s.games_done)
    Write-Host ("局面数      : {0}" -f $s.positions)
    Write-Host ("平均手数    : {0}   中位 {1}   最长 {2}" -f $s.avg_plies, $s.median_plies, $s.max_plies_seen)
    Write-Host ("和棋率      : {0:P1}（仅统计分出胜负的局）" -f [double]$s.draw_rate)
    Write-Host ("未终局      : {0}" -f $s.unfinished)
    Write-Host ("结束原因    : {0}" -f ($s.reasons | ConvertTo-Json -Compress))
    Write-Host ("胜者分布    : {0}" -f ($s.winners | ConvertTo-Json -Compress))
    Write-Host ("吞吐        : {0} 局面/秒" -f $s.positions_per_second)
    Write-Host ("汇总文件    : {0}" -f $summary)
    Write-Host "==========================================" -ForegroundColor Green
}

# ---------------- 主循环
if ($Once) {
    Show-Status | Out-Null
    Show-Errors
    exit 0
}

while ($true) {
    $done = Show-Status
    if (Test-Path $summary) {
        Show-Errors
        Show-Summary
        break
    }
    if (-not (Get-Alive)) {
        Write-Host "`n进程已退出，但 summary.json 还没生成 —— 大概率中途报错了。" -ForegroundColor Yellow
        Show-Errors
        Write-Host ("已完成 {0}/{1} 局（重跑时会按 manifest 断点续传，不会重复）" -f $done, $Total)
        exit 1
    }
    Start-Sleep -Seconds $Interval
}
