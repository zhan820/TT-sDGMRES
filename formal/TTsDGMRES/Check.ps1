# Verify the on-disk project. No changes to the user or machine PATH.
$ErrorActionPreference = 'Stop'
$oldThreads = $env:LEAN_NUM_THREADS
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:LEAN_NUM_THREADS = '2'
    $version = & lean --version
    if ($LASTEXITCODE -ne 0 -or $version -notmatch 'version 4\.26\.0,') { throw 'Lean 4.26.0 is required.' }
    Write-Output $version
    & lake build
    if ($LASTEXITCODE -ne 0) { throw 'Lake build failed.' }
    $files = Get-ChildItem -LiteralPath 'TTsDGMRES' -Filter '*.lean' -File
    $rootCount = ($files | Select-String -Pattern '^(theorem|lemma)\s+' | Measure-Object).Count
    $auditCount = (Select-String -LiteralPath 'Audit.lean' -Pattern '^\s+\x60\x60TTsDGMRES\.' | Measure-Object).Count
    if ($rootCount -ne $auditCount) { throw "Audit list is out of date ($auditCount / $rootCount)." }
    & lake env lean -DwarningAsError=true Audit.lean
    if ($LASTEXITCODE -ne 0) { throw 'Kernel dependency audit failed.' }
} finally {
    Pop-Location
    $env:LEAN_NUM_THREADS = $oldThreads
}
