$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $buildDir = Join-Path (Resolve-Path '../..') 'cache/paper-build'
    New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
    foreach ($lang in @('en', 'zh')) {
        & tectonic --keep-logs --outdir $buildDir "paper-$lang.tex"
        if ($LASTEXITCODE -ne 0) { throw "Compilation failed for $lang" }
        $log = Get-Content -Raw -LiteralPath (Join-Path $buildDir "paper-$lang.log")
        if ($log -match 'Missing character:|Overfull \\[hv]box|Citation [^\r\n]* undefined|There were undefined references') {
            throw "Check the final $lang TeX log in cache/paper-build"
        }
        Copy-Item -LiteralPath (Join-Path $buildDir "paper-$lang.pdf") -Destination "paper-$lang.pdf" -Force
    }
} finally { Pop-Location }
