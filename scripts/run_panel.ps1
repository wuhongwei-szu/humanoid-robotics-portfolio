#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$RestoreRoot,
    [Parameter(Mandatory)][ValidateSet('turns','start-check','starts','square-check','squares','preview-check','previews','turn-repeats')][string]$Panel,
    [string]$Image = 't800-smp-runtime:restore',
    [string]$OutputDir,
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$Panel = $Panel.ToLowerInvariant()
$root = (Resolve-Path -LiteralPath $RestoreRoot).Path
$code = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../code')).Path
$selection = (Get-Content -LiteralPath (Join-Path $root 'selected_models.json') -Raw | ConvertFrom-Json).steering
if ($selection.prior_ee_contract -cne 'walk12' -or $selection.task_id -cne 'Smp-Steering-Natural-T800') {
    throw 'Use the walk12 recovery bundle with the Natural steering evaluation.'
}
$inputs = @{}
foreach ($key in 'checkpoint','prior','normalization') {
    $item = Get-Item -LiteralPath (Join-Path $root $selection.$key)
    if ((Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash -ine $selection."$($key)_sha256") {
        throw "Selected $key does not match the restored bundle."
    }
    $inputs[$key] = $item
}
$mounts = [ordered]@{
    work = $code
    smp = Join-Path $root 'source/smp'
    mjlab = Join-Path $root 'source/mjlab'
    native = Join-Path $root 'source/engineai_robotics_native_sdk'
    prior = $inputs.prior.DirectoryName
    checkpoint = $inputs.checkpoint.DirectoryName
}
$dockerArgs = @('run','--rm','--pull=never','--network=none','--entrypoint','python',
    '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONUNBUFFERED=1','-e','MUJOCO_GL=disable',
    '-e','ENGINEAI_NATIVE_SDK_ROOT=/native','-e','SMP_T800_PRIOR=/prior/pretrained.pt',
    '-e','PYTHONPATH=/mjlab/src:/smp/src:/work')
foreach ($key in $mounts.Keys) {
    $source = (Resolve-Path -LiteralPath $mounts[$key]).Path
    $dockerArgs += @('--mount',"type=bind,source=$source,target=/$key,readonly")
}
$runner = @($Image, '-B','/work/run_steering_panel.py','--panel',$Panel)
if ($PlanOnly) {
    $dockerArgs += $runner + '--list'
} else {
    if (-not $OutputDir) {
        $OutputDir = Join-Path $root ("new-evaluation/" + $Panel + (Get-Date -Format '-yyyyMMdd-HHmmss'))
    }
    if (Test-Path -LiteralPath $OutputDir) { throw "Use a new output directory: $OutputDir" }
    $out = (New-Item -ItemType Directory -Path $OutputDir).FullName
    $cache = (New-Item -ItemType Directory -Path (Join-Path $root 'new-evaluation/warp-cache') -Force).FullName
    $dockerArgs += @('--gpus','all',
        '--mount',"type=bind,source=$cache,target=/root/.cache/warp",
        '--mount',"type=bind,source=$out,target=/evaluation")
    $dockerArgs += $runner + @('--checkpoint',"/checkpoint/$($inputs.checkpoint.Name)",'--output-dir','/evaluation/results')
}
& docker @dockerArgs
if ($LASTEXITCODE -ne 0) { throw "Panel $Panel failed. Keep the logs and use a new directory to retry." }
if (-not $PlanOnly) { Write-Output (Join-Path $out 'results') }
