# Sync code and experiment results from the AMAX server to the local workspace.
#
# Usage (run from the local repository root):
#   powershell -File scripts/sync_from_server.ps1 -What code
#   powershell -File scripts/sync_from_server.ps1 -What results
#   powershell -File scripts/sync_from_server.ps1 -What all
#
# The server root defaults to /opt/data/private/experiment and can be
# overridden with -RemoteRoot or the EXPERIMENT_SERVER_ROOT environment variable.
# Sync direction is server -> local; same-name files are overwritten.
#
# Only source code and result JSON/log files are kept locally. Checkpoints and
# pickles are regenerable artifacts: they stay on the server so a results pull
# does not copy bulk data onto a local disk.
[CmdletBinding()]
param(
    [ValidateSet("code", "results", "all")]
    [string]$What = "all",
    [string]$RemoteHost = "amax",
    [int]$Port = 0,
    [string]$IdentityFile = "",
    [string]$RemoteRoot = $env:EXPERIMENT_SERVER_ROOT,
    [string]$LocalRoot = ""
)

$ErrorActionPreference = "Stop"

if (-not $RemoteRoot) {
    $RemoteRoot = "/opt/data/private/experiment"
}
if (-not $LocalRoot) {
    $LocalRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
}
$RemoteRoot = $RemoteRoot.TrimEnd("/")

$CodeDirs = @("memwam", "data", "scripts", "tests", "configs")
$CodeFiles = @("README.md", "pyproject.toml")
$ResultDirs = @(
    "outputs/official_eval",
    "outputs/baseline",
    "outputs/memory",
    "outputs/injection",
    "outputs/evaluation",
    "outputs/memwam/rl_eval",
    "outputs/memwam/memory_trajectory_transformer/navtest_eval_trust_region_full",
    "outputs/memwam/memory_trajectory_transformer/navtest_eval_trust_region_gated_full",
    "outputs/latent_init"
)

$SshArgs = @("-o", "StrictHostKeyChecking=accept-new")
$ScpArgs = @("-o", "StrictHostKeyChecking=accept-new")
if ($Port -gt 0) {
    $SshArgs += @("-p", "$Port")
    $ScpArgs += @("-P", "$Port")
}
if ($IdentityFile) {
    $SshArgs += @("-i", $IdentityFile, "-o", "IdentitiesOnly=yes")
    $ScpArgs += @("-i", $IdentityFile, "-o", "IdentitiesOnly=yes")
}

function Test-RemotePath {
    param([string]$RelativePath)
    & ssh @SshArgs $RemoteHost "test -e '$RemoteRoot/$RelativePath'"
    return ($LASTEXITCODE -eq 0)
}

function Invoke-Pull {
    param(
        [string]$RelativePath,
        [switch]$Directory
    )
    if (-not (Test-RemotePath $RelativePath)) {
        Write-Warning "Remote path not found: $RemoteRoot/$RelativePath; skipping"
        return $false
    }

    $local = Join-Path $LocalRoot $RelativePath
    if ($Directory) {
        New-Item -ItemType Directory -Force -Path $local | Out-Null
        $remote = "${RemoteHost}:$RemoteRoot/$RelativePath/."
    }
    else {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $local) | Out-Null
        $remote = "${RemoteHost}:$RemoteRoot/$RelativePath"
    }

    & scp @ScpArgs -r -q $remote $local
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed: $RelativePath"
    }
    Write-Host "  synced $RelativePath"
    return $true
}

function Show-Summary {
    param([string]$RelativePath)
    $path = Join-Path $LocalRoot $RelativePath
    if (-not (Test-Path $path)) {
        return
    }
    if (Test-Path $path -PathType Container) {
        $files = @(Get-ChildItem $path -Recurse -File)
        $size = ($files | Measure-Object -Property Length -Sum).Sum
        if (-not $size) { $size = 0 }
        $mb = [math]::Round($size / 1MB, 2)
        Write-Host ("  {0}: {1} files, {2} MB" -f $RelativePath, $files.Count, $mb)
        $newest = $files | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($newest) {
            Write-Host ("    newest: {0} ({1})" -f $newest.FullName, $newest.LastWriteTime)
        }
    }
    else {
        $item = Get-Item $path
        Write-Host ("  {0}: {1} bytes" -f $RelativePath, $item.Length)
    }
}

function Remove-LocalPycache {
    foreach ($dir in @("memwam", "data", "scripts", "tests", "configs")) {
        $target = Join-Path $LocalRoot $dir
        if (Test-Path $target) {
            Get-ChildItem $target -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
                Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Remove-BulkArtifacts {
    param([string]$RelativePath)
    $root = Join-Path $LocalRoot $RelativePath
    if (-not (Test-Path $root)) { return }
    $extensions = @(".npz", ".npy", ".pkl", ".pt", ".ptc")
    $files = Get-ChildItem $root -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $extensions -contains $_.Extension.ToLower() }
    if (-not $files) { return }
    $mb = [math]::Round((($files | Measure-Object -Property Length -Sum).Sum) / 1MB, 2)
    $files | Remove-Item -Force -ErrorAction SilentlyContinue
    Write-Host ("  pruned {0} bulk artifacts ({1} MB) under {2}" -f $files.Count, $mb, $RelativePath)
}

Write-Host "Syncing from ${RemoteHost}:${RemoteRoot} to $LocalRoot (mode: $What)"

if ($What -eq "code" -or $What -eq "all") {
    Write-Host "[code]"
    foreach ($dir in $CodeDirs) {
        Invoke-Pull $dir -Directory | Out-Null
    }
    foreach ($file in $CodeFiles) {
        Invoke-Pull $file | Out-Null
    }
    Remove-LocalPycache
}

if ($What -eq "results" -or $What -eq "all") {
    Write-Host "[results]"
    foreach ($dir in $ResultDirs) {
        Invoke-Pull $dir -Directory | Out-Null
        Remove-BulkArtifacts $dir
    }
}

Write-Host "[local summary]"
if ($What -eq "code" -or $What -eq "all") {
    foreach ($p in ($CodeDirs + $CodeFiles)) {
        Show-Summary $p
    }
}
if ($What -eq "results" -or $What -eq "all") {
    foreach ($p in $ResultDirs) {
        Show-Summary $p
    }
}

Write-Host "Sync complete."
