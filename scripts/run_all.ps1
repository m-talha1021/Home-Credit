<#
.SYNOPSIS
    One-command runner for the Home Credit project (Windows PowerShell).

.EXAMPLE
    .\scripts\run_all.ps1 -DataDir "D:\p230577\DS project\required data\home-credit-default-risk\home-credit-default-risk"

.EXAMPLE
    .\scripts\run_all.ps1 -Fast
#>
param(
    [string]$DataDir = "",
    [switch]$Fast,
    [switch]$SkipInstall,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "== Home Credit pipeline ==" -ForegroundColor Cyan
Write-Host "Project root: $Root"

if (-not $SkipInstall) {
    Write-Host "Installing pinned dependencies..." -ForegroundColor Yellow
    python -m pip install --disable-pip-version-check -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
}

$argsList = @("-m", "src.run_pipeline", "--seed", "$Seed")
if ($Fast) { $argsList += "--fast" }
if ($DataDir -ne "") { $argsList += @("--data-dir", $DataDir) }

Write-Host "Running: python $($argsList -join ' ')" -ForegroundColor Cyan
python @argsList
if ($LASTEXITCODE -ne 0) { throw "Pipeline failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host "Done. Open reports\final_report.pdf and slides\project_walkthrough.pdf" -ForegroundColor Green
