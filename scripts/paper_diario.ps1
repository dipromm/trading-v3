# Paper trading diario (fase 4): baja precios y series, y avanza las carteras de papel.
# Pensado para el Programador de tareas de Windows, de martes a sábado por la mañana
# (procesa el cierre del día anterior). Las órdenes propuestas quedan en data\runs.duckdb.
# Uso: powershell -ExecutionPolicy Bypass -File scripts\paper_diario.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$log = "data\paper_diario.log"
function Run($argsList) {
    "$(Get-Date -Format s) python -m trader $argsList" | Out-File -Append $log
    # PowerShell 5.1 convierte en error cualquier línea de stderr (los logs de python):
    # aquí manda el código de salida
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & python -m trader @argsList *>&1 | Out-File -Append $log
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) { throw "Fallo: python -m trader $argsList" }
}
Run @("data", "update")
# c2_votes = el sistema; spy_trend y spy = listones con los que compararlo
foreach ($s in @("c2_votes", "spy_trend", "spy")) {
    Run @("paper", "step", $s)
}
