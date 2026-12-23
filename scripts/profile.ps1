# Author: Lechnio (https://github.com/Lechnio)
# Profiles every GPU kernel (CUDA) with Nsight Compute and writes one report
# per kernel to target\profile\<kernel>.ncu-repz (open them in ncu-ui).
#
# Reading the GPU's performance counters needs administrator rights, unless
# they are opened to all users in the NVIDIA Control Panel. Running this from
# an administrator PowerShell changes no setting: the rights end with it.
#
# Before: Nsight Compute unpacked into .tools\nsight, and the tests built with
# CUDA as the normal user:  .\scripts\cargo.cmd test --release --no-run
#
#   .\scripts\profile.ps1                    all kernels
#   .\scripts\profile.ps1 zipaes rar5        some of them
#   .\scripts\profile.ps1 zipcrypto_deflate zipcrypto_stored

param([Parameter(ValueFromRemainingArguments = $true)] [string[]] $Kernels)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw 'Run this from an administrator PowerShell (the GPU counters need it).' }

$ncu = Get-ChildItem (Join-Path $Root '.tools\nsight') -Recurse -Filter ncu.bat -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $ncu) { throw 'Nsight Compute not found in .tools\nsight.' }
$tests = Get-ChildItem (Join-Path $Root 'target\release') -Recurse -Filter 'unlockit-*.exe' |
    Where-Object { $_.Directory.Name -in @('out', 'deps') } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $tests) { throw 'Test binary not found: run .\scripts\cargo.cmd test --release --no-run first.' }

# kernel -> the benchmark target that launches it, a password length, and the
# launches to skip. The KDF kernels fill the GPU from the first batch; the
# ZipCrypto batches start small and grow x4 per launch, so the profiled launch
# is a later, full-size one (the mask is long enough to reach it).
$plan = [ordered]@{
    zipaes            = @('zip-aes128', 4, 0)
    rar5              = @('rar5', 4, 0)
    rar3              = @('rar3-hp', 4, 0)
    sevenzip          = @('7z', 4, 0)
    zipcrypto_deflate = @('zipcrypto-defl', 8, 6)
    zipcrypto_stored  = @('zipcrypto-store1k', 8, 6)
}
if ($Kernels) { @($plan.Keys) | Where-Object { $_ -notin $Kernels } | ForEach-Object { $plan.Remove($_) } }

$out = Join-Path $Root 'target\profile'
New-Item -ItemType Directory -Force $out | Out-Null
$env:BENCH_GPU_ONLY = '1'
$env:BENCH_GPU_API = 'cuda'

foreach ($kernel in @($plan.Keys)) {
    $env:BENCH_ONLY = $plan[$kernel][0]
    $env:BENCH_LEN = $plan[$kernel][1]
    Write-Host "`n=== $kernel" -ForegroundColor Cyan
    # one launch, every metric section, with the kernel source lines
    & $ncu.FullName -k $kernel --launch-skip $plan[$kernel][2] -c 1 --set full --import-source yes -f -o (Join-Path $out $kernel) `
        $tests.FullName bench::bench_all --exact --ignored --nocapture
    if ($LASTEXITCODE -ne 0) { Write-Warning "${kernel}: ncu exited with $LASTEXITCODE" }
}
Write-Host "`nReports: $out" -ForegroundColor Green
