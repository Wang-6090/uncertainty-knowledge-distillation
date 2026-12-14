<#
.SYNOPSIS
    按 Pilot-B 协议顺序训练四个 student arm（单进程串行，避免显卡满负荷 TDR）。

.DESCRIPTION
    每个 arm 使用同一 teacher、seed、manifest 与 `--teacher-epochs 30`；
    任一 arm 失败即停止，不覆盖已有输出目录（train_stanford_dogs.py 自身拒绝复用目录）。

.EXAMPLE
    .\scripts\run_pilot_b_arms.ps1 -RunRoot runs/dogs_pilot_b/dogs-aed0c44fee00-5c9ab81fa4db
#>
param(
    [Parameter(Mandatory=$true)][string]$DataRoot,
    [Parameter(Mandatory=$true)][string]$Manifest,
    [Parameter(Mandatory=$true)][string]$AuditReport,
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [string]$Python = 'python',
    [int]$Seed = 20261207,
    [int]$TeacherEpochs = 30,
    [string]$Arms = 'ce,standard_kd,head_uncertainty_kd,mc_epistemic_kd'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) { throw "Python executable not found: $Python" }

Push-Location $root
try {
    foreach ($arm in ($Arms -split ',')) {
        $arm = $arm.Trim()
        if (-not $arm) { continue }
        $output = Join-Path $RunRoot "student_$arm"
        Write-Host "=== arm $arm -> $output ==="
        & $Python scripts\train_stanford_dogs.py student `
            --data-root $DataRoot `
            --manifest $Manifest `
            --audit-report $AuditReport `
            --teacher-checkpoint (Join-Path $RunRoot 'teacher_b\teacher.pt') `
            --output $output `
            --seed $Seed `
            --teacher-epochs $TeacherEpochs `
            --arm $arm `
            --device cuda `
            --num-workers 0 `
            --execute
        if ($LASTEXITCODE -ne 0) {
            throw "arm $arm failed with exit code $LASTEXITCODE; stopping the sequence"
        }
        Write-Host "=== arm $arm done ==="
    }
    Write-Host 'ALL ARMS COMPLETE'
}
finally {
    Pop-Location
}
