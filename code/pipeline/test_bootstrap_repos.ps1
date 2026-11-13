& {
    $ErrorActionPreference = 'Stop'
    $temporary = [IO.Path]::GetFullPath((Join-Path ([IO.Path]::GetTempPath()) ('pipeline-bootstrap-test-' + [guid]::NewGuid())))
    New-Item -ItemType Directory -Path $temporary | Out-Null
    try {
        $state = @{ Calls = 0; FailureAt = 0 }
        function git {
            $state.Calls++
            $exitCode = if ($state.Calls -eq $state.FailureAt) { 17 } else { 0 }
            Set-Variable -Name LASTEXITCODE -Scope 1 -Value $exitCode
        }
        foreach ($failureAt in @(1, 2)) {
            $state.Calls = 0
            $state.FailureAt = $failureAt
            $failed = $false
            try {
                & (Join-Path $PSScriptRoot 'bootstrap_repos.ps1') -Root (Join-Path $temporary "failure-$failureAt")
            } catch {
                if ($_.Exception.Message -notlike '*git failed with exit code 17*') { throw }
                $failed = $true
            }
            if (-not $failed -or $state.Calls -ne $failureAt) {
                throw "Pipeline bootstrap continued after Git failure at operation $failureAt"
            }
        }
        Write-Host 'pipeline bootstrap failure handling PASS: clone, checkout'
    } finally {
        $resolved = (Resolve-Path -LiteralPath $temporary).Path
        if ($resolved -ne $temporary) { throw "Unexpected test cleanup target: $resolved" }
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
