<#
.SYNOPSIS
Run the pedestrian hide-seek-build-breach arena in headless Webots (fast mode).

.DESCRIPTION
Launches webots.exe in batch / fast / no-rendering mode with the arena world.
The arena_supervisor controller is the only controller; it runs the shared
ArenaCore rules engine plus the two team policies (scripted / random /
passive / exported NumPy GRU actor .npz), teleports the ten stock Pedestrian
PROTO instances and the 16 props, and writes per-team datasets plus
summary.json.  The rest of the configuration is passed through environment
variables.  Webots batch stdout is not reliable, so success is judged from
summary.json only.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/final_showcase -Episodes 3 -Seed 0 `
    -HiderPolicy data/train/sp_comm/exports/final_hider.npz `
    -SeekerPolicy data/train/sp_comm/exports/final_seeker.npz -TeamSizes "5,5;4,4;5,5"

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\run_webots_episodes.ps1 `
    -RunDir data/webots_runs/smoke -SmokeSeconds 4 -SmokeReport data/webots_runs/smoke_report.json
#>
param(
    [string]$RunDir = "",
    [int]$Episodes = 1,
    [int]$Seed = 0,
    [string]$HiderPolicy = "scripted",
    [string]$SeekerPolicy = "scripted",
    [string]$TeamSizes = "5,5",
    [ValidateSet("1", "0")] [string]$Comm = "1",
    [ValidateSet("1", "0")] [string]$Deterministic = "1",
    [ValidateSet("1", "0")] [string]$Randomize = "1",
    [ValidateSet("1", "0")] [string]$Smooth = "1",
    [ValidateSet("1", "0")] [string]$SaveDatasets = "1",
    [ValidateSet("1", "0")] [string]$SaveNpz = "1",
    [int]$MaxSteps = 320,
    [double]$SmokeSeconds = 0,
    [string]$SmokeReport = "",
    [int]$TimeoutSeconds = 300,
    [string]$WebotsExe = "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe",
    [switch]$KeepWindow
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$world = Join-Path $root "worlds\hide_and_seek_arena.wbt"
if (-not (Test-Path $world)) { throw "World not found: $world" }
if (-not (Test-Path $WebotsExe)) { throw "Webots executable not found: $WebotsExe" }
if (-not $RunDir) {
    $RunDir = "data/webots_runs/run_{0}_seed{1}" -f (Get-Date -Format "yyyyMMdd-HHmmss"), $Seed
}
$leaf = Split-Path -Leaf $RunDir
$logDir = Join-Path $root "data\webots_runs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ($leaf + ".log")

$env:ARENA_TEAM_SIZES = $TeamSizes
$env:ARENA_SEED = "$Seed"
$env:ARENA_HIDER_POLICY = $HiderPolicy
$env:ARENA_SEEKER_POLICY = $SeekerPolicy
$env:ARENA_COMM = $Comm
$env:ARENA_DETERMINISTIC = $Deterministic
$env:ARENA_RANDOMIZE = $Randomize
$env:ARENA_SMOOTH = $Smooth
$env:ARENA_SAVE_DATASETS = $SaveDatasets
$env:ARENA_SAVE_NPZ = $SaveNpz
$env:ARENA_MAX_STEPS = "$MaxSteps"
$env:ARENA_RUN_DIR = $RunDir
if ($SmokeSeconds -gt 0) {
    $env:ARENA_SMOKE_SECONDS = "$SmokeSeconds"
    $env:ARENA_EPISODES = "0"
    if ($SmokeReport) { $env:ARENA_SMOKE_REPORT = $SmokeReport }
} else {
    $env:ARENA_EPISODES = "$Episodes"
    $env:ARENA_SMOKE_SECONDS = "0"
    Remove-Item Env:ARENA_SMOKE_REPORT -ErrorAction SilentlyContinue
}

$webotsArgs = @("--batch", "--mode=fast", "--no-rendering", "--minimize", $world)
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $WebotsExe -ArgumentList $webotsArgs -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError ($log + ".err") -WindowStyle Hidden
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while (-not $p.HasExited -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 400 }
$timedOut = $false
if (-not $p.HasExited) {
    $timedOut = $true
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
}
$sw.Stop()

Remove-Item Env:ARENA_EPISODES, Env:ARENA_RUN_DIR, Env:ARENA_SEED, Env:ARENA_TEAM_SIZES,
    Env:ARENA_HIDER_POLICY, Env:ARENA_SEEKER_POLICY, Env:ARENA_COMM, Env:ARENA_DETERMINISTIC,
    Env:ARENA_RANDOMIZE, Env:ARENA_SMOOTH, Env:ARENA_SAVE_DATASETS, Env:ARENA_SAVE_NPZ,
    Env:ARENA_MAX_STEPS, Env:ARENA_SMOKE_SECONDS, Env:ARENA_SMOKE_REPORT -ErrorAction SilentlyContinue

if ($timedOut) {
    Write-Output "TIMEOUT after $([math]::Round($sw.Elapsed.TotalSeconds,1))s (log: $log)"
    exit 124
}
Write-Output ("finished exit={0} wall={1}s log={2}" -f $p.ExitCode, [math]::Round($sw.Elapsed.TotalSeconds, 1), $log)

$summaryRel = if ($SmokeSeconds -gt 0 -and $SmokeReport) { $SmokeReport } elseif ($SmokeSeconds -gt 0 -and (Test-Path (Join-Path $RunDir "summary.json"))) { Join-Path $RunDir "summary.json" } else { Join-Path $RunDir "summary.json" }
$summaryPath = if ([System.IO.Path]::IsPathRooted($summaryRel)) { $summaryRel } else { Join-Path $root $summaryRel }
if (Test-Path $summaryPath) {
    $s = Get-Content $summaryPath -Raw | ConvertFrom-Json
    Write-Output ("summary ok={0} mode={1} joints_driven={2}" -f $s.ok, $s.mode, $s.world.joints_driven)
    if ($s.run) {
        $agg = $s.run.aggregate
        Write-Output ("episodes_completed={0} hider_wins={1} seeker_wins={2} mean_captures={3} missing_actions={4} warnings={5}" -f `
            $agg.episodes_completed, $agg.hider_wins, $agg.seeker_wins, $agg.mean_captures, `
            $s.run.missing_actions, $s.run.warnings.Count)
        $s.run.episodes | ForEach-Object {
            Write-Output ("  ep{0}: {1}v{2} winner={3} steps={4} caps={5} hret={6} sret={7} wall={8}s" -f `
                $_.episode_id, $_.hiders, $_.seekers, $_.winner, $_.steps, $_.captures, `
                $_.hider_return, $_.seeker_return, $_.wall_seconds)
        }
        Write-Output ("timing: wall={0}s sim={1}s wall_per_sim_s={2} control_steps={3} basic_steps={4}" -f `
            $s.run.timing.wall_seconds, $s.run.timing.sim_seconds, $s.run.timing.wall_per_sim_second, `
            $s.run.timing.control_steps_total, $s.run.timing.basic_steps_total)
    }
} else {
    Write-Output "summary not found: $summaryPath"
}
if ($p.ExitCode -ne 0) { exit $p.ExitCode }
exit 0
