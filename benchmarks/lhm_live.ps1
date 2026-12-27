# Samples the CPU sensors of LibreHardwareMonitorLib and writes a JSON file.
# Requires elevation for the WinRing0 driver. Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File lhm_live.ps1 `
#     -Lib <LibreHardwareMonitorLib.dll> -Out <snapshot.json> [-Seconds 900]
param(
  [Parameter(Mandatory = $true)][string]$Lib,
  [Parameter(Mandatory = $true)][string]$Out,
  [int]$Seconds = 900,
  [int]$IntervalMs = 2000
)
$ErrorActionPreference = 'Stop'

function Write-Snapshot($obj) {
  $obj | ConvertTo-Json -Compress | Set-Content -Path $Out -Encoding utf8
}

try {
  Add-Type -Path $Lib
  $computer = New-Object LibreHardwareMonitor.Hardware.Computer
  $computer.IsCpuEnabled = $true
  $computer.Open()
} catch {
  Write-Snapshot @{ error = $_.Exception.Message }
  exit 1
}

$deadline = (Get-Date).AddSeconds($Seconds)
try {
  while ((Get-Date) -lt $deadline) {
    $temp = $null
    $power = $null
    $names = New-Object System.Collections.Generic.List[string]
    foreach ($hw in $computer.Hardware) {
      $hw.Update()
      foreach ($s in $hw.Sensors) {
        if ($s.Value -eq $null) { continue }
        if ($null -eq $temp -and $s.SensorType -eq 'Temperature' -and $s.Name -match 'CPU|Core|Tctl') {
          $temp = [double]$s.Value
          $names.Add($s.Name)
        }
        if ($null -eq $power -and $s.SensorType -eq 'Power' -and $s.Name -match 'Package|CPU') {
          $power = [double]$s.Value
          $names.Add($s.Name)
        }
      }
    }
    Write-Snapshot @{
      temperature_c = $temp
      power_w = $power
      sensor_names = @($names | Select-Object -Unique)
      ts = (Get-Date -Format o)
    }
    Start-Sleep -Milliseconds $IntervalMs
  }
} catch {
  Write-Snapshot @{ error = $_.Exception.Message }
} finally {
  $computer.Close()
}
