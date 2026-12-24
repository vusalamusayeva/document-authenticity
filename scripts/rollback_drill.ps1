param(
    [Parameter(Mandatory = $true)]
    [string]$TargetImage,
    [string]$ComposeFile = "docker-compose.staging.yml",
    [string]$HealthUrl = "http://127.0.0.1:8000/health"
)

$sw = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Rollback started -> $TargetImage"

if (Test-Path $ComposeFile) {
    $content = Get-Content $ComposeFile -Raw
    $updated = $content -replace "image:\s*.*", "image: $TargetImage"
    Set-Content -Path $ComposeFile -Value $updated -Encoding utf8
}

if (Get-Command docker -ErrorAction SilentlyContinue) {
    docker compose -f $ComposeFile up -d --pull never
} else {
    Write-Warning "docker CLI not found on this host; compose file updated for staging execution."
}

$ok = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $r = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 3
        if ($r.StatusCode -eq 200) { $ok = $true; break }
    } catch { Start-Sleep -Seconds 2 }
}

$sw.Stop()
$rtoSec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
$withinSla = ($rtoSec -le 900)
Write-Output "ROLLBACK_RTO_SEC=$rtoSec WITHIN_15M_SLA=$withinSla HEALTH_OK=$ok"
