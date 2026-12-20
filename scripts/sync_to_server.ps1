# Push local code to the experiment server.
#
# Usage (run from the local repository root):
#   powershell -File scripts/sync_to_server.ps1 -RemoteHost amax
#   powershell -File scripts/sync_to_server.ps1 -Port 25901
#   powershell -File scripts/sync_to_server.ps1 -RemoteHost "root@<server>" -Port <port> -IdentityFile "$HOME\.ssh\id_ed25519"
#
# The platform assigns an SSH port per interactive instance, so -Port is
# required in practice. When -Port is omitted, the SSH config entry
# (Host $RemoteHost) is used as-is.
#
# Sync direction is local -> server; same-name files are overwritten.
[CmdletBinding()]
param(
    [string]$RemoteHost = "amax",
    [int]$Port = 0,
    [string]$IdentityFile = "",
    [string]$RemoteRoot = $env:EXPERIMENT_SERVER_ROOT,
    [string]$LocalRoot = "",
    [switch]$IncludeThirdParty
)

$ErrorActionPreference = "Stop"

if (-not $RemoteRoot) {
    $RemoteRoot = "/opt/data/private/experiment"
}
if (-not $LocalRoot) {
    $LocalRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
}
$RemoteRoot = $RemoteRoot.TrimEnd("/")

$CodeDirs = @("memwam", "memwam_test", "data", "scripts", "tests", "configs")
$CodeFiles = @("README.md", "pyproject.toml")
if ($IncludeThirdParty) {
    $CodeDirs += "third_party"
}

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

& ssh @SshArgs $RemoteHost "mkdir -p '$RemoteRoot'"
if ($LASTEXITCODE -ne 0) {
    throw "failed to prepare remote root: ${RemoteHost}:${RemoteRoot}"
}

Write-Host "Pushing code from $LocalRoot to ${RemoteHost}:${RemoteRoot}"

foreach ($dir in $CodeDirs) {
    $local = Join-Path $LocalRoot $dir
    if (-not (Test-Path $local)) {
        Write-Warning "Local path not found: $dir; skipping"
        continue
    }
    & ssh @SshArgs $RemoteHost "mkdir -p '$RemoteRoot/$dir'"
    if ($LASTEXITCODE -ne 0) {
        throw "failed to create remote directory: $dir"
    }
    & scp @ScpArgs -r -q "$local/." "${RemoteHost}:${RemoteRoot}/${dir}/"
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed: $dir"
    }
    Write-Host "  uploaded $dir"
}

foreach ($file in $CodeFiles) {
    $local = Join-Path $LocalRoot $file
    if (-not (Test-Path $local)) {
        Write-Warning "Local file not found: $file; skipping"
        continue
    }
    & scp @ScpArgs -q $local "${RemoteHost}:${RemoteRoot}/${file}"
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed: $file"
    }
    Write-Host "  uploaded $file"
}

Write-Host "Push complete."
