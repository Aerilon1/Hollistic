<#
.SYNOPSIS
  Make Hollistic-<version>-Setup.exe from a finished portable folder.

.DESCRIPTION
  Build the folder first with make-portable.ps1 (BUILDING.md has the full command), then run this.
  Needs Inno Setup 6 (https://jrsoftware.org/isinfo.php). Stops if the folder is incomplete or the
  installer is over GitHub's 2 GiB limit for a release file. Writes a .sha256 file beside it.

.EXAMPLE
  powershell -File packaging/windows/build-installer.ps1 -Stage dist\Hollistic -Out dist
#>
param(
  [Parameter(Mandatory)] [string] $Stage,
  [string] $Out = '',
  [string] $Iscc = ''
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Stage = (Resolve-Path $Stage).Path.TrimEnd('\')
if (-not $Out) { $Out = Join-Path $Root 'dist' }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path.TrimEnd('\')

if (-not $Iscc) {
  $Iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $Iscc) { throw 'Inno Setup 6 was not found: install it, or pass -Iscc <path to ISCC.exe>' }

foreach ($f in 'effectcraft.exe', 'effectcraft-cli.exe', 'effectcraft-ml-worker.exe', 'effectcraft-ml-worker-sm75.exe', 'effectcraft-ml-worker-cpu.exe',
  'MODELS.txt', 'NOTICE', 'LICENSE-MIT', 'LICENSE-APACHE', 'ATTRIBUTION.md', 'licenses', 'runtime', 'models') {
  if (-not (Test-Path (Join-Path $Stage $f))) { throw "$Stage has no ${f}: build it with make-portable.ps1 -Bundle first" }
}
$m = Select-String -Path (Join-Path $Root 'Cargo.toml') -Pattern '^version\s*=\s*"([0-9.]+)"' | Select-Object -First 1
if (-not $m) { throw 'no version in Cargo.toml' }
$Ver = $m.Matches[0].Groups[1].Value

& $Iscc '/Qp' "/DStageDir=$Stage" "/DOutDir=$Out" "/DAppVer=$Ver" (Join-Path $PSScriptRoot 'hollistic.iss')
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed ($LASTEXITCODE)" }

$Setup = Join-Path $Out "Hollistic-$Ver-Setup.exe"
$Size = (Get-Item $Setup).Length
if ($Size -ge 2GB) { throw ('{0} is {1:N2} GiB: GitHub release files must be under 2 GiB. Leave a part out with -BundleIds.' -f $Setup, ($Size / 1GB)) }
$Hash = (Get-FileHash $Setup -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$Setup.sha256", "$Hash  $(Split-Path $Setup -Leaf)`n")
Write-Host ('{0}  {1:N2} GiB  sha256 {2}' -f $Setup, ($Size / 1GB), $Hash)
