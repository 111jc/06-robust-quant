$ErrorActionPreference = 'Stop'
$base = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$free = @('R','S','T','U','V','W','X','Y','Z') | Where-Object { -not (Test-Path ($_ + ':\')) } | Select-Object -First 1
if (-not $free) { throw 'A temporary free drive letter is needed for Lean 4.11 on Unicode paths' }
$drive = $free + ':'
& subst.exe $drive $base
if ($LASTEXITCODE -ne 0) { throw 'Unable to map the project directory' }
$oldPath = $env:Path
$oldSysroot = $env:LEAN_SYSROOT
$oldLake = $env:LAKE_HOME
try {
    Push-Location ($drive + '\formal')
    $tool = $drive + '\cache\tools\lean-4.11.0-windows'
    $env:LEAN_SYSROOT = $tool
    $env:LAKE_HOME = $tool
    $env:Path = "$tool\bin;$oldPath"
    & "$tool\bin\lake.exe" build *> ../logs/lake-build.log
    if ($LASTEXITCODE -ne 0) { throw (Get-Content ../logs/lake-build.log -Raw) }
    & "$tool\bin\lake.exe" env lean RobustQuant.lean *> ../logs/axioms.log
    if ($LASTEXITCODE -ne 0) { throw 'Kernel audit failed' }
    Get-Content ../logs/axioms.log
    foreach ($inputFile in Get-ChildItem -File -Filter 'Measured*.lean') {
        $label = $inputFile.BaseName.Substring(8).ToLower()
        $log = "../logs/certificate-$label.log"
        & "$tool\bin\lake.exe" env lean $inputFile.Name *> $log
        if ($LASTEXITCODE -ne 0) { throw (Get-Content $log -Raw) }
        Get-Content $log
    }
} finally {
    Pop-Location
    $env:Path = $oldPath
    $env:LEAN_SYSROOT = $oldSysroot
    $env:LAKE_HOME = $oldLake
    & subst.exe $drive /D
}
