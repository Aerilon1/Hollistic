<#
.SYNOPSIS
  Build Hollistic and put together a portable folder: unzip anywhere, double-click, no installer.

.DESCRIPTION
  Produces <Out> (default: dist\Hollistic) holding:
    effectcraft.exe                 the editor (run this)
    effectcraft-cli.exe             command-line tool (render, ai-check)
    effectcraft-ml-worker.exe       the process that runs the AI models (captions, upscaling, ...)
    effectcraft-ml-worker-sm75.exe  the same worker for GTX 16-series / RTX 20-series cards
    effectcraft-ml-worker-cpu.exe   the same worker without CUDA, for PCs without an NVIDIA card
    portable.txt                    keeps settings in HollisticData beside the program
    README.txt                      what Hollistic is, what it needs, what is included and what
                                    downloads later, how to start, where settings live, how to remove it
                                    (the user guide is built into the program: Help menu, F1)
    runtime\                        the NVIDIA CUDA and ONNX Runtime libraries, when -RuntimeFrom is given
    NOTICE, LICENSE-*, ATTRIBUTION.md

  The AI worker needs the CUDA toolkit 13.x (nvcc on PATH) to build. Without it, pass -NoCuda for
  a CPU-only worker, or -NoWorker to skip the AI worker (the editor runs; AI features say they
  are not installed).

  The worker is built twice when -Sm75 is given: once for the builder's card family
  (CUDA_COMPUTE_CAP, default 120 = RTX 50-series) and once with CUDA_COMPUTE_CAP=75 in its own
  target folder (target\sm75), which runs on every card from the GTX 16-series up. For a package
  aimed at GTX 1660-class PCs, -Sm75 is the one that matters. The worker without CUDA is always
  built too, in target\cpu: PCs without an NVIDIA card start that one. -CpuWorker with -NoWorker
  builds only that one and leaves the CUDA workers already in <Out> as they are.

  -Profile picks the cargo profile: 'release' (slowest build, fastest program: use it for what you
  hand out) or 'gate' (quick build for trying changes; defined in the repository's
  .cargo\config.toml).

  -Jobs limits parallel compile jobs (0 = cargo's default, all cores).

  Folder names of the build PC: rustc writes the source path of every crate into the programs
  (panic messages). The script's own builds map them to neutral names with --remap-path-prefix
  (the home folder to 'home', the checkout to 'hollistic', a target folder outside the checkout
  to 'target', CARGO_HOME to 'cargo', RUSTUP_HOME to 'rustup'). The flags are added to the rustc
  flags of the script's cargo runs only, so your own cargo builds are unchanged (a later plain
  cargo build of the same profile recompiles once, because the flags differ).

  -NoPathCheck skips the check after staging. Without it, every .exe in <Out> is searched (as
  UTF-8 and UTF-16LE text, ignoring case) for the builder's user name as a folder name, the home
  folder, the checkout, the target folder, CARGO_HOME and RUSTUP_HOME; any hit stops the script
  with an error listing them. Programs built outside the script (-SkipBuild after a plain cargo
  build) fail it: rebuild without -SkipBuild. Use -NoPathCheck only for a folder that you alone
  will use; -Zip refuses it.

  -Clean deletes <Out>\HollisticData before staging. HollisticData holds the builder's settings,
  recent projects, logs and AI model folder: it must never be handed out. The script never copies
  it and -Zip leaves it out, but without -Clean an existing one stays in <Out> and the script
  warns about it.

  Bundling the AI parts (the release package, AI features work without a download):
  -Bundle puts the default set into <Out>\runtime and <Out>\models: runtime (the AI libraries),
  voice-isolation, interpolation, faces, dub-voice and cutout. -BundleIds <id,id,...> picks
  another set (implies -Bundle; ids as 'effectcraft-cli setup list' shows them). <Out>\runtime
  and <Out>\models are emptied first. Every file is got by the staged effectcraft-cli.exe itself
  ('setup download', the same code and pinned SHA-256 people's copies use), run with this PC's
  own AI settings hidden from it (AI_MODELS_DIR, EFFECTCRAFT_*, a private LOCALAPPDATA/APPDATA),
  so nothing comes from this PC's model or runtime folders. Anything that can't be got stops the
  script, naming the part.
  -WeightsFrom <folder> supplies the parts with no public download (interpolation's RIFE file, cutout's sam2\ files):
  'setup import <id> --from <folder>' copies them in only when size and SHA-256 match the
  catalog. The folder is only read; the file is looked for at its catalog path
  (rife4.25\rife4.25-fp16.onnx), under frame-weights\, or by name.
  -BundleCache <folder> (default <target>\bundle-cache) keeps every verified download, so the
  next package downloads nothing (~1.8 GB the first time). A cached file is used only after its
  size and SHA-256 are checked again.
  -RuntimeFrom <folder with ort\ and cuda\bin\> takes the AI libraries from a folder instead of
  downloading them ('setup import runtime'): every DLL of the catalog must be there with its
  exact size, or the script stops.
  Silero's voice detector is not bundled: only Auto captions uses it (and works without it), so it
  comes with that download.

  The zip (-Zip): one plain .zip (Deflate; 7-Zip when installed, else .NET) that Windows Explorer
  can open, with one top folder, Hollistic\ (so <Out> must be named Hollistic). It never holds
  HollisticData, logs, .part files, download leftovers or the bundle cache. It must stay under
  2 GiB (GitHub's limit per release file): over that, the script stops with a size table. Leave
  out optional parts in this order: dub-voice (the English voice,
  336 MB). Beside it: <zip>.sha256 and Hollistic.package-manifest.json (version, commit, every
  file's size and SHA-256; the same manifest is package-manifest.json inside the folder).
  -ZipTool auto|7zip|dotnet picks the zipper (auto: 7-Zip when found).

  Licences: licenses\ in <Out> gets the notices of every AI part that is in the folder (from
  packaging\windows\licenses), and MODELS.txt lists what is included, what downloads later and
  its size, and which downloads are for personal, non-commercial use only.

.EXAMPLE
  powershell -File packaging/windows/make-portable.ps1 -Sm75 -Bundle -WeightsFrom D:\weights -Clean -Zip
  powershell -File packaging/windows/make-portable.ps1 -Sm75 -BundleIds runtime,voice-isolation,faces -Zip
  powershell -File packaging/windows/make-portable.ps1 -Sm75 -RuntimeFrom D:\ai-runtime -Clean -Zip
  powershell -File packaging/windows/make-portable.ps1 -Profile gate -NoWorker
  powershell -File packaging/windows/make-portable.ps1 -SkipBuild -Zip
#>
param(
  [string] $Out = '',
  [ValidateSet('release', 'gate')] [string] $Profile = 'release',
  [switch] $SkipBuild,
  [switch] $NoWorker,
  [switch] $NoCuda,
  [switch] $Sm75,
  [switch] $CpuWorker,
  [string] $RuntimeFrom = '',
  [int] $Jobs = 0,
  [switch] $Zip,
  [switch] $Clean,
  [switch] $NoPathCheck,
  [switch] $Bundle,
  [string[]] $BundleIds = @(),
  [string] $WeightsFrom = '',
  [string] $BundleCache = '',
  [ValidateSet('auto', '7zip', 'dotnet')] [string] $ZipTool = 'auto'
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $Out) { $Out = Join-Path $Root 'dist\Hollistic' }
# Absolute paths (relative to the current folder): the CLI runs below and .NET get them as they are.
function Resolve-Arg([string] $Path) {
  if (-not $Path) { return '' }
  return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path).TrimEnd('\', '/')
}
$Out = Resolve-Arg $Out
$RuntimeFrom = Resolve-Arg $RuntimeFrom
$WeightsFrom = Resolve-Arg $WeightsFrom
$BundleCache = Resolve-Arg $BundleCache
$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Root 'target' }
$Bin = Join-Path $TargetDir $Profile
$Sm75Target = Join-Path $TargetDir 'sm75'
$Sm75Bin = Join-Path $Sm75Target $Profile
$CpuTarget = Join-Path $TargetDir 'cpu'
$CpuBin = Join-Path $CpuTarget $Profile
if ($Zip -and $NoPathCheck) { throw '-Zip makes a folder to hand out: it cannot be combined with -NoPathCheck' }

# ---- bundle settings -------------------------------------------------------------------------
# What -Bundle puts in the package: every part small enough whose licence allows shipping it.
# Download-only (licence or size): captions, captions-small, translate, word-timing (CC-BY-NC),
# upscale (CC-BY-NC-SA), objects (GPL-3.0 weights), speakers, scene-cuts, matte.
$DefaultBundle = @('runtime', 'voice-isolation', 'interpolation', 'faces', 'dub-voice', 'cutout')
# Parts with no public download: only -WeightsFrom can supply them.
$LocalOnly = @('interpolation', 'voice-isolation-best', 'cutout')
# Left out first when the zip is over 2 GiB.
$DropOrder = @('dub-voice')
# The licence folders (packaging\windows\licenses\<name>) each bundled part needs.
$LicenseDirs = @{
  'runtime'         = @('onnxruntime', 'nvidia-cuda', 'nvidia-cudnn')
  'voice-isolation' = @('deepfilternet')
  'interpolation'   = @('rife')
  'faces'           = @('mediapipe', 'yunet')
  'dub-voice'       = @('kokoro-82m', 'cmudict')
  'roto'            = @('mobilesam')
  'cutout'          = @('sam2')
}
$ZipLimit = [int64] 2147483648 # 2 GiB: GitHub's limit per release file
$Ids = @()
foreach ($b in $BundleIds) { $Ids += @($b -split '[,\s]+' | Where-Object { $_ }) }
if ($Ids.Count -gt 0) { $Bundle = $true } elseif ($Bundle) { $Ids = $DefaultBundle }
if (-not $BundleCache) { $BundleCache = Join-Path $TargetDir 'bundle-cache' }
if ($Bundle) {
  foreach ($id in $Ids) {
    if (($LocalOnly -contains $id) -and -not $WeightsFrom) {
      throw "-Bundle: '$id' has no public download. Pass -WeightsFrom <folder that holds its files> (for interpolation: rife4.25\rife4.25-fp16.onnx), or leave it out with -BundleIds"
    }
    if (-not $LicenseDirs.ContainsKey($id)) {
      throw "-Bundle: no licence texts are known for '$id'. Add them under packaging\windows\licenses and to `$LicenseDirs first"
    }
  }
  if ($WeightsFrom -and -not (Test-Path -LiteralPath $WeightsFrom -PathType Container)) { throw "-WeightsFrom $WeightsFrom is not a folder" }
}

function Invoke-Native([string] $What, [scriptblock] $Block) {
  Write-Output "==> $What"
  & $Block
  if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
}

function Get-FullPath([string] $Path) {
  if (-not $Path) { return '' }
  return [System.IO.Path]::GetFullPath($Path).TrimEnd('\', '/')
}

# The build PC's folders. CARGO_HOME and RUSTUP_HOME default to ~\.cargo and ~\.rustup.
$HomeDir = Get-FullPath $(if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME })
$CargoHome = Get-FullPath $(if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HomeDir '.cargo' })
$RustupHome = Get-FullPath $(if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $HomeDir '.rustup' })
$RootFull = Get-FullPath $Root
$TargetFull = Get-FullPath $TargetDir
$UserName = if ($env:USERNAME) { $env:USERNAME } elseif ($HomeDir) { Split-Path -Leaf $HomeDir } else { '' }

# --remap-path-prefix flags, most general first: rustc applies the last one that matches.
function Get-RemapFlags {
  $pairs = @()
  if ($HomeDir) { $pairs += , @($HomeDir, 'home') }
  $pairs += , @($RootFull, 'hollistic')
  if (-not $TargetFull.StartsWith($RootFull + '\', [System.StringComparison]::OrdinalIgnoreCase)) { $pairs += , @($TargetFull, 'target') }
  $pairs += , @($CargoHome, 'cargo')
  $pairs += , @($RustupHome, 'rustup')
  $flags = @()
  foreach ($p in $pairs) { $flags += "--remap-path-prefix=$($p[0])=$($p[1])" }
  return $flags
}

# Runs $Block with the remap flags added to the rustc flags. CARGO_ENCODED_RUSTFLAGS keeps paths
# with spaces whole; it takes precedence over RUSTFLAGS, so an existing RUSTFLAGS is carried into it.
function Invoke-RemappedBuild([string] $What, [scriptblock] $Block) {
  $beforeEncoded = $env:CARGO_ENCODED_RUSTFLAGS
  $sep = [string][char]0x1f
  $existing = @()
  if ($env:CARGO_ENCODED_RUSTFLAGS) { $existing = $env:CARGO_ENCODED_RUSTFLAGS -split $sep }
  elseif ($env:RUSTFLAGS) { $existing = @($env:RUSTFLAGS -split '\s+' | Where-Object { $_ }) }
  $env:CARGO_ENCODED_RUSTFLAGS = (@($existing) + @(Get-RemapFlags)) -join $sep
  try { Invoke-Native $What $Block }
  finally {
    if ($null -eq $beforeEncoded) { Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue }
    else { $env:CARGO_ENCODED_RUSTFLAGS = $beforeEncoded }
  }
}

# The strings that name the build PC: the home folder, the checkout, the target folder,
# CARGO_HOME and RUSTUP_HOME (with \, / and \\ separators) and the user name as a folder name.
function Get-BuildPcNeedles {
  $needles = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
  foreach ($b in @($HomeDir, $RootFull, $TargetFull, $CargoHome, $RustupHome)) {
    if (-not $b) { continue }
    [void] $needles.Add($b)
    [void] $needles.Add($b.Replace('\', '/'))
    [void] $needles.Add($b.Replace('\', '\\'))
  }
  if ($UserName) {
    foreach ($form in @("\$UserName\", "/$UserName/", "\\$UserName\\")) { [void] $needles.Add($form) }
  }
  return @($needles)
}

# Every .exe under $Folder, and every other file under 8 MB (the docs, licences, manifest,
# MODELS.txt and the small text files of models\ and runtime\), holding one of $Needles as UTF-8
# or UTF-16LE text (ignoring case), as 'file: needle (encoding)' lines. HollisticData (never
# handed out) is skipped. Nothing when the folder is clean.
function Find-BuildPcPaths([string] $Folder, [string[]] $Needles) {
  # Latin-1 maps each byte to one char, so searching the bytes becomes a string search.
  $latin1 = [System.Text.Encoding]::GetEncoding(28591)
  $encodings = @(@('UTF-8', [System.Text.Encoding]::UTF8), @('UTF-16LE', [System.Text.Encoding]::Unicode))
  $patterns = @()
  foreach ($n in $Needles) { foreach ($enc in $encodings) { $patterns += , @($n, $enc[0], $latin1.GetString($enc[1].GetBytes($n))) } }
  $data = Join-Path $Folder 'HollisticData'
  $hits = @()
  $files = Get-ChildItem -LiteralPath $Folder -Recurse -File |
    Where-Object { -not $_.FullName.StartsWith($data + '\', [System.StringComparison]::OrdinalIgnoreCase) -and ($_.Extension -eq '.exe' -or $_.Length -lt 8MB) }
  foreach ($f in $files) {
    $text = $latin1.GetString([System.IO.File]::ReadAllBytes($f.FullName))
    $rel = $f.FullName.Substring($Folder.TrimEnd('\').Length + 1)
    foreach ($p in $patterns) {
      if ($text.IndexOf($p[2], [System.StringComparison]::OrdinalIgnoreCase) -ge 0) { $hits += "${rel}: '$($p[0])' ($($p[1]))" }
    }
    $text = $null
  }
  return $hits
}

# ---- bundle helpers --------------------------------------------------------------------------

# Runs the staged effectcraft-cli.exe with this PC's AI settings hidden: no AI_MODELS_DIR or
# EFFECTCRAFT_* variables, and LOCALAPPDATA / APPDATA / USERPROFILE in a private folder, so it sees only the
# package (portable mode keeps its settings in <Out>\HollisticData). Returns its standard output
# lines when -Capture, else lets them through. Throws on a non-zero exit.
function Invoke-PackageCli([string] $What, [string[]] $CliArgs, [switch] $Capture) {
  $cli = Join-Path $Out 'effectcraft-cli.exe'
  $profileDir = Join-Path $BundleCache 'profile'
  $hide = @('AI_MODELS_DIR') + @(Get-ChildItem Env: | Where-Object { $_.Name -like 'EFFECTCRAFT_*' } | ForEach-Object { $_.Name })
  $saved = @{}
  # USERPROFILE / HOME / TORCH_HOME too: a model in the builder's own PyTorch cache counts as
  # installed for the builder, and must not be listed as part of the package.
  foreach ($n in ($hide + @('LOCALAPPDATA', 'APPDATA', 'USERPROFILE', 'HOME', 'TORCH_HOME'))) { $saved[$n] = [Environment]::GetEnvironmentVariable($n, 'Process') }
  try {
    foreach ($n in $hide) { [Environment]::SetEnvironmentVariable($n, $null, 'Process') }
    foreach ($sub in @('Local', 'Roaming')) { New-Item -ItemType Directory -Force -Path (Join-Path $profileDir $sub) | Out-Null }
    $env:LOCALAPPDATA = Join-Path $profileDir 'Local'
    $env:APPDATA = Join-Path $profileDir 'Roaming'
    New-Item -ItemType Directory -Force -Path (Join-Path $profileDir 'Home') | Out-Null
    $env:USERPROFILE = Join-Path $profileDir 'Home'
    $env:HOME = $env:USERPROFILE
    [Environment]::SetEnvironmentVariable('TORCH_HOME', $null, 'Process')
    Write-Host "==> $What"
    if ($Capture) { $lines = & $cli @CliArgs } else { & $cli @CliArgs | ForEach-Object { Write-Host "  $_" } }
    if ($LASTEXITCODE -ne 0) { throw "$What failed (effectcraft-cli exit code $LASTEXITCODE)" }
    if ($Capture) { return $lines }
  } finally {
    foreach ($n in $saved.Keys) { [Environment]::SetEnvironmentVariable($n, $saved[$n], 'Process') }
  }
}

# The AI parts as the staged CLI sees them in the package ('setup list --json').
function Get-PackageParts {
  $lines = Invoke-PackageCli 'listing the AI parts in the package' @('setup', 'list', '--json') -Capture
  $json = (@($lines) | Where-Object { $_ -match '^\s*\[' } | Select-Object -Last 1)
  if (-not $json) { throw "effectcraft-cli setup list --json printed no list: $($lines -join ' ')" }
  return @(ConvertFrom-Json $json)
}

# `1.6 GB`, `336 MB`, `8.6 MB`, `512 KB`, as the app quotes download sizes.
function Format-Size([double] $Bytes) {
  if ($Bytes -ge 1e9) { return '{0:N1} GB' -f ($Bytes / 1e9) }
  if ($Bytes -ge 1e7) { return '{0:N0} MB' -f ($Bytes / 1e6) }
  if ($Bytes -ge 1e6) { return '{0:N1} MB' -f ($Bytes / 1e6) }
  return '{0:N0} KB' -f [math]::Ceiling($Bytes / 1e3)
}

# What a packaged file belongs to, for the size table.
function Get-PartOf([string] $Rel) {
  $r = $Rel.Replace('/', '\')
  switch -regex ($r) {
    '^runtime\\ort\\' { return 'runtime: ONNX Runtime' }
    '^runtime\\cuda\\' { return 'runtime: NVIDIA CUDA + cuDNN' }
    '^models\\frame-weights\\rife' { return 'interpolation (RIFE)' }
    '^models\\audio\\dfn3\\' { return 'voice-isolation (DeepFilterNet3)' }
    '^models\\roto\\face_landmarker' { return 'faces (MediaPipe)' }
    '^models\\roto\\face_detection_yunet' { return 'faces (YuNet)' }
    '^models\\roto\\mobile_sam' { return 'roto (MobileSAM)' }
    '^models\\frame-weights\\sam2\\' { return 'cutout (SAM 2.1 Tiny)' }
    '^models\\kokoro-82m\\' { return 'dub-voice (Kokoro-82M)' }
    '^models\\vad\\' { return 'captions (Silero VAD)' }
    '^models\\' { return 'models: other' }
    '^effectcraft-ml-worker' { return 'programs: AI workers' }
    '^[^\\]+\.exe$' { return 'programs: editor + CLI' }
    '^docs\\' { return 'help pages' }
    '^licenses\\' { return 'licences' }
    default { return 'other files' }
  }
}

# The files that go into the package, relative to $Out: never HollisticData, logs, .part files,
# download leftovers or write probes.
function Get-PackageFiles {
  $root = $Out.TrimEnd('\')
  Get-ChildItem -LiteralPath $root -Recurse -File | ForEach-Object { $_.FullName.Substring($root.Length + 1) } | Where-Object {
    $_ -notmatch '^(HollisticData|logs)(\\|$)' -and $_ -notmatch '\.part$' -and $_ -notmatch '(^|\\)(downloads|\.downloads)\\' -and $_ -notmatch '(^|\\)\.write-test-'
  } | Sort-Object
}

$JobArgs = @()
if ($Jobs -gt 0) { $JobArgs = @('-j', "$Jobs") }
$WithWorker = -not $NoWorker
$Cuda = $WithWorker -and -not $NoCuda
if ($Sm75 -and -not $Cuda) { throw '-Sm75 builds a CUDA worker: it cannot be combined with -NoWorker or -NoCuda' }

if (-not $SkipBuild) {
  Push-Location $Root
  try {
    $Packages = @('-p', 'effectcraft', '-p', 'effectcraft-cli')
    $Features = @()
    if ($WithWorker) { $Packages += @('-p', 'effectcraft-ml-worker') }
    if ($Cuda) {
      if (-not (Get-Command nvcc.exe -ErrorAction SilentlyContinue)) {
        throw 'nvcc not found: install the CUDA toolkit 13.x, or pass -NoCuda (CPU-only AI) or -NoWorker (no AI)'
      }
      $Features = @('--features', 'effectcraft-ml-worker/cuda')
    }
    Invoke-RemappedBuild "cargo build ($Profile)" { cargo build --profile $Profile --locked @JobArgs @Packages @Features }
    if ($Sm75) {
      $before = $env:CUDA_COMPUTE_CAP
      $env:CUDA_COMPUTE_CAP = '75'
      try {
        Invoke-RemappedBuild 'cargo build (AI worker for GTX 16 / RTX 20 cards)' {
          cargo build --profile $Profile --locked @JobArgs -p effectcraft-ml-worker --features effectcraft-ml-worker/cuda --target-dir $Sm75Target
        }
      } finally { $env:CUDA_COMPUTE_CAP = $before }
    }
    if ($Cuda -or $CpuWorker) {
      Invoke-RemappedBuild 'cargo build (AI worker for PCs without an NVIDIA card)' {
        cargo build --profile $Profile --locked @JobArgs -p effectcraft-ml-worker --target-dir $CpuTarget
      }
    }
  } finally { Pop-Location }
}

# ---- stage -----------------------------------------------------------------------------------
foreach ($need in @('effectcraft.exe', 'effectcraft-cli.exe')) {
  if (-not (Test-Path -LiteralPath (Join-Path $Bin $need))) { throw "$need is not in $Bin (build first, or drop -SkipBuild)" }
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$dataDir = Join-Path $Out 'HollisticData'
if ($Clean -and (Test-Path -LiteralPath $dataDir)) {
  Remove-Item -LiteralPath $dataDir -Recurse -Force
  Write-Output "Removed $dataDir"
}
# Only the program's own files are replaced: HollisticData (settings) and runtime\ stay as they are.
Copy-Item -LiteralPath (Join-Path $Bin 'effectcraft.exe'), (Join-Path $Bin 'effectcraft-cli.exe') -Destination $Out -Force
if ($WithWorker) {
  $worker = Join-Path $Bin 'effectcraft-ml-worker.exe'
  if (Test-Path -LiteralPath $worker) {
    # A plain `cargo build` or `cargo test` after the CUDA build replaces the worker in the target
    # folder with a CPU-only one (same file name): with -SkipBuild that went into a package, and
    # every AI feature ran on the processor.
    if ($Cuda) {
      $said = try { (& $worker --version 2>$null | Out-String) } catch { '' }
      if ($said -match 'cuda: false') {
        throw "$worker is a CPU-only build: build it again with --features effectcraft-ml-worker/cuda (run without -SkipBuild), or pass -NoCuda"
      }
      if ($said -notmatch 'cuda: true') { Write-Warning "could not ask $worker whether it is a CUDA build" }
    }
    Copy-Item -LiteralPath $worker -Destination $Out -Force
  }
  else { Write-Warning "effectcraft-ml-worker.exe is not in ${Bin}: the folder is made without the AI worker" }
}
$sm75Exe = Join-Path $Sm75Bin 'effectcraft-ml-worker.exe'
if (Test-Path -LiteralPath $sm75Exe) {
  Copy-Item -LiteralPath $sm75Exe -Destination (Join-Path $Out 'effectcraft-ml-worker-sm75.exe') -Force
} elseif ($Sm75) { throw "the sm75 worker was not built ($sm75Exe)" }
$cpuExe = Join-Path $CpuBin 'effectcraft-ml-worker.exe'
if (($Cuda -or $CpuWorker) -and (Test-Path -LiteralPath $cpuExe)) {
  Copy-Item -LiteralPath $cpuExe -Destination (Join-Path $Out 'effectcraft-ml-worker-cpu.exe') -Force
} elseif ($CpuWorker) { throw "the worker without CUDA was not built ($cpuExe)"
} elseif ($Cuda) { Write-Warning "no worker without CUDA ($cpuExe): cutouts are slower on PCs without an NVIDIA card" }

Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'portable.txt') -Destination $Out -Force
foreach ($f in @('NOTICE', 'LICENSE-APACHE', 'LICENSE-MIT', 'ATTRIBUTION.md')) {
  Copy-Item -LiteralPath (Join-Path $Root $f) -Destination $Out -Force
}
# The user guide is built into the program (Help > Hollistic Help, F1, made from docs\user), so
# the folder gets no docs: the developer docs stay in the source tree. A docs\ left by an older
# package is removed. README.txt tells the recipient how to start.
Remove-Item -Recurse -Force (Join-Path $Out 'docs') -ErrorAction SilentlyContinue
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README.txt') -Destination $Out -Force

if ($RuntimeFrom) {
  if (-not (Test-Path -LiteralPath (Join-Path $RuntimeFrom 'ort\onnxruntime.dll'))) {
    throw "-RuntimeFrom $RuntimeFrom has no ort\onnxruntime.dll (expected the folders ort\ and cuda\bin\)"
  }
}
$rt = Join-Path $Out 'runtime'
$modelsOut = Join-Path $Out 'models'
$hadData = Test-Path -LiteralPath $dataDir
if ($Bundle) {
  $cacheFull = Get-FullPath $BundleCache
  if ($cacheFull.StartsWith((Get-FullPath $Out) + '\', [System.StringComparison]::OrdinalIgnoreCase)) { throw "-BundleCache $BundleCache is inside ${Out}: put it somewhere else" }
  New-Item -ItemType Directory -Force -Path $BundleCache | Out-Null
  # A fresh start: every bundled file is got and checked again (from the cache when it is there).
  foreach ($d in @($rt, $modelsOut)) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
  $started = Get-Date
  Write-Output "==> bundling: $($Ids -join ', ')"
  if ($RuntimeFrom -and ($Ids -contains 'runtime')) {
    Invoke-PackageCli "AI libraries from $RuntimeFrom (sizes checked against the catalog)" @('setup', 'import', 'runtime', '--from', $RuntimeFrom)
  }
  foreach ($id in @($Ids | Where-Object { $LocalOnly -contains $_ })) {
    Invoke-PackageCli "$id from -WeightsFrom (size and SHA-256 checked)" @('setup', 'import', $id, '--from', $WeightsFrom)
  }
  $get = @($Ids | Where-Object { ($LocalOnly -notcontains $_) -and -not ($_ -eq 'runtime' -and $RuntimeFrom) })
  if ($get.Count -gt 0) {
    Invoke-PackageCli "downloading $($get -join ', ') (verified; cache $BundleCache)" (@('setup', 'download', '--no-needs', '--cache', $BundleCache) + $get)
  }
  Write-Output ('Bundle step: {0:N0} s' -f ((Get-Date) - $started).TotalSeconds)
} elseif ($RuntimeFrom) {
  Invoke-PackageCli "AI libraries from $RuntimeFrom (sizes checked against the catalog)" @('setup', 'import', 'runtime', '--from', $RuntimeFrom)
} elseif (-not (Test-Path -LiteralPath (Join-Path $Out 'runtime\ort\onnxruntime.dll'))) {
  Write-Warning 'no runtime\ folder: the editor runs, but AI features need the NVIDIA libraries (pass -Bundle, or -RuntimeFrom <folder with ort\ and cuda\bin\>)'
}

# ---- licences and MODELS.txt -----------------------------------------------------------------
$parts = Get-PackageParts
$included = @($parts | Where-Object { $_.state -eq 'installed' } | ForEach-Object { $_.id })
if ($Bundle) {
  foreach ($id in $Ids) {
    if ($included -notcontains $id) {
      $p = $parts | Where-Object { $_.id -eq $id } | Select-Object -First 1
      $why = if ($p) { "$($p.state) $($p.message)$($p.reason)".Trim() } else { 'unknown part' }
      throw "bundle: $id is not complete in the package after getting it ($why)"
    }
  }
}
$licOut = Join-Path $Out 'licenses'
if (Test-Path -LiteralPath $licOut) { Remove-Item -LiteralPath $licOut -Recurse -Force }
$licSrc = Join-Path $PSScriptRoot 'licenses'
$licNames = @()
foreach ($id in $included) {
  if ($LicenseDirs.ContainsKey($id)) { $licNames += $LicenseDirs[$id] }
  else {
    $msg = "the package holds '$id', but no licence texts are known for it (add them under packaging\windows\licenses)"
    if ($Zip) { throw $msg } else { Write-Warning $msg }
  }
}
if ($licNames.Count -gt 0) {
  New-Item -ItemType Directory -Force -Path $licOut | Out-Null
  Copy-Item -LiteralPath (Join-Path $licSrc 'README.txt') -Destination $licOut
  foreach ($n in ($licNames | Select-Object -Unique)) { Copy-Item -Recurse -LiteralPath (Join-Path $licSrc $n) -Destination (Join-Path $licOut $n) }
}
$crlf = "`r`n"
$m = @('Hollistic: the AI parts', '=======================', '',
  'AI features need an NVIDIA graphics card (GTX 16-series or newer). Face finding, removing',
  'backgrounds, voice isolation, the Roto Brush model and the English voice also work without',
  'one, only slower. Plain editing needs none of this.', '',
  'Included in this folder (they work without a download):')
$inc = @($parts | Where-Object { $included -contains $_.id })
if ($inc.Count -eq 0) { $m += '  (none)' }
foreach ($p in $inc) { $m += "  - $($p.name) [$($p.id)], $(Format-Size $p.installedBytes): $($p.whatFor)" }
$m += @('', 'Downloaded when you need them (Hollistic shows the size and asks first; or run',
  '"effectcraft-cli setup download <name>" in this folder). Sizes are the download:')
foreach ($p in @($parts | Where-Object { ($included -notcontains $_.id) -and ($LocalOnly -notcontains $_.id) })) {
  $m += "  - $($p.name) [$($p.id)], $(Format-Size $p.downloadBytes): $($p.whatFor)"
}
$m += @('', 'Not available as a download (only a Hollistic folder that includes them has them):')
$noDl = @($parts | Where-Object { ($included -notcontains $_.id) -and ($LocalOnly -contains $_.id) })
if ($noDl.Count -eq 0) { $m += '  (none)' }
foreach ($p in $noDl) { $m += "  - $($p.name) [$($p.id)]: $($p.whatFor)" }
$m += @('', 'Licence limits:')
foreach ($p in @($parts | Where-Object { $_.licence })) { $m += "  - $($p.name) [$($p.id)]: $($p.licence)" }
$m += @('  Everything else is under an open licence (MIT, Apache-2.0, BSD) or, for the NVIDIA',
  '  libraries, NVIDIA''s licence that allows shipping them with an application.', '',
  'The licence texts of everything included are in the licenses folder.')
[System.IO.File]::WriteAllText((Join-Path $Out 'MODELS.txt'), ($m -join $crlf) + $crlf, (New-Object System.Text.UTF8Encoding($false)))
# The CLI runs above made HollisticData in portable mode: it was not there before, so it goes.
if (-not $hadData -and (Test-Path -LiteralPath $dataDir)) { Remove-Item -LiteralPath $dataDir -Recurse -Force }
foreach ($left in @((Join-Path $rt 'downloads'), (Join-Path $modelsOut '.downloads'))) {
  if (Test-Path -LiteralPath $left) { Remove-Item -LiteralPath $left -Recurse -Force }
}

# ---- manifest (with -Zip) --------------------------------------------------------------------
$manifestName = 'package-manifest.json'
$manifestPath = Join-Path $Out $manifestName
Remove-Item -LiteralPath $manifestPath -Force -ErrorAction SilentlyContinue
if ($Zip) {
  Write-Output '==> writing package-manifest.json (SHA-256 of every file)'
  $version = ''
  foreach ($line in Get-Content -LiteralPath (Join-Path $Root 'Cargo.toml')) { if ($line -match '^version\s*=\s*"([^"]+)"') { $version = $Matches[1]; break } }
  $commit = (& git -C $Root rev-parse --short=12 HEAD 2>$null)
  $dirty = [bool](& git -C $Root status --porcelain --untracked-files=no 2>$null)
  $global:LASTEXITCODE = 0
  $entries = @()
  $total = [int64] 0
  foreach ($rel in Get-PackageFiles) {
    if ($rel -eq $manifestName) { continue }
    $full = Join-Path $Out $rel
    $len = (Get-Item -LiteralPath $full).Length
    $total += $len
    $entries += [ordered]@{ path = $rel.Replace('\', '/'); size = $len; sha256 = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant() }
  }
  $manifest = [ordered]@{
    name = 'Hollistic'; version = $version; commit = "$commit"; uncommittedChanges = $dirty; profile = $Profile
    bundled = @($included); files = $entries.Count; bytes = $total; entries = $entries
  }
  [System.IO.File]::WriteAllText($manifestPath, (ConvertTo-Json $manifest -Depth 5), (New-Object System.Text.UTF8Encoding($false)))
}

# ---- check -----------------------------------------------------------------------------------
if ($NoPathCheck) {
  Write-Warning '-NoPathCheck: the programs were not checked for the build PC''s folder names; do not hand this folder out'
} else {
  Write-Output '==> checking the programs for the build PC''s folder names'
  $hits = @(Find-BuildPcPaths $Out (Get-BuildPcNeedles))
  if ($hits.Count -gt 0) {
    $hits | ForEach-Object { Write-Output "  $_" }
    throw "the programs in $Out name the build PC's folders ($($hits.Count) hits above). Build them with this script (without -SkipBuild) so the paths are remapped."
  }
}
if (Test-Path -LiteralPath $dataDir) {
  Write-Warning "$dataDir holds this PC's settings, recent projects and logs: never hand it out (-Zip leaves it out; -Clean deletes it)"
}

$size = (Get-ChildItem -Recurse -File -LiteralPath $Out | Measure-Object -Property Length -Sum).Sum
Write-Output ("Portable folder: {0} ({1:N0} MB)" -f $Out, ($size / 1MB))

if ($Zip) {
  # One top folder, Hollistic\, so unzipping gives a folder named like the program.
  $outFull = Get-FullPath $Out
  if ((Split-Path -Leaf $outFull) -ne 'Hollistic') { throw "-Zip: the folder must be named Hollistic (it is the zip's top folder), not $(Split-Path -Leaf $outFull)" }
  $zipPath = "$outFull.zip"
  $shaPath = "$zipPath.sha256"
  $manifestBeside = "$outFull.package-manifest.json"
  foreach ($p in @($zipPath, $shaPath, $manifestBeside)) { Remove-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue }
  # The settings folder, logs, .part files and download leftovers are never packed.
  $files = @(Get-PackageFiles)
  $sevenZip = $null
  if ($ZipTool -ne 'dotnet') {
    $c = Get-Command 7z.exe -ErrorAction SilentlyContinue
    if ($c) { $sevenZip = $c.Source }
    elseif ($env:ProgramFiles -and (Test-Path -LiteralPath (Join-Path $env:ProgramFiles '7-Zip\7z.exe'))) { $sevenZip = Join-Path $env:ProgramFiles '7-Zip\7z.exe' }
    if (-not $sevenZip -and $ZipTool -eq '7zip') { throw '-ZipTool 7zip: 7z.exe was not found' }
  }
  $started = Get-Date
  if ($sevenZip) {
    Write-Output "==> zipping $($files.Count) files with 7-Zip (Deflate)"
    $list = Join-Path ([System.IO.Path]::GetTempPath()) ("hollistic-zip-list-{0}.txt" -f $PID)
    [System.IO.File]::WriteAllLines($list, [string[]] @($files | ForEach-Object { "Hollistic\$_" }), (New-Object System.Text.UTF8Encoding($false)))
    Push-Location (Split-Path -Parent $outFull)
    try {
      & $sevenZip a -tzip -mm=Deflate -mx=7 -mmt=on -scsUTF-8 -bso0 -bsp0 $zipPath "@$list"
      if ($LASTEXITCODE -ne 0) { throw "7-Zip failed with exit code $LASTEXITCODE" }
    } finally { Pop-Location; Remove-Item -LiteralPath $list -Force -ErrorAction SilentlyContinue }
  } else {
    Write-Output "==> zipping $($files.Count) files with .NET (Deflate, optimal)"
    Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
    $fs = [System.IO.File]::Open($zipPath, [System.IO.FileMode]::CreateNew)
    try {
      $za = New-Object System.IO.Compression.ZipArchive($fs, [System.IO.Compression.ZipArchiveMode]::Create)
      try {
        foreach ($rel in $files) {
          [void] [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($za, (Join-Path $outFull $rel), 'Hollistic/' + $rel.Replace('\', '/'), [System.IO.Compression.CompressionLevel]::Optimal)
        }
      } finally { $za.Dispose() }
    } finally { $fs.Dispose() }
  }
  Write-Output ('Zipped in {0:N0} s' -f ((Get-Date) - $started).TotalSeconds)

  # Check the zip as a recipient's unzip sees it: the same files, one top folder, nothing private.
  Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
  $want = @{}
  foreach ($rel in $files) { $want['Hollistic/' + $rel.Replace('\', '/')] = $rel }
  $packed = @{}
  $za = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
  try {
    foreach ($e in $za.Entries) {
      if ($e.FullName.EndsWith('/')) { continue }
      if (-not $want.ContainsKey($e.FullName)) { throw "the zip holds an unexpected entry: $($e.FullName)" }
      $packed[$e.FullName] = $e.CompressedLength
    }
  } finally { $za.Dispose() }
  $absent = @($want.Keys | Where-Object { -not $packed.ContainsKey($_) })
  if ($absent.Count -gt 0) { throw "the zip lacks $($absent.Count) files, first: $($absent[0])" }

  # The size table: what each part costs on disk and in the zip.
  $table = @{}
  foreach ($k in $want.Keys) {
    $part = Get-PartOf $want[$k]
    if (-not $table.ContainsKey($part)) { $table[$part] = @(0, [int64] 0, [int64] 0) }
    $row = $table[$part]
    $table[$part] = @(($row[0] + 1), ($row[1] + (Get-Item -LiteralPath (Join-Path $outFull $want[$k])).Length), ($row[2] + $packed[$k]))
  }
  $zipSize = (Get-Item -LiteralPath $zipPath).Length
  Write-Output ''
  Write-Output ('{0,-36} {1,6} {2,14} {3,14}' -f 'part', 'files', 'bytes', 'in the zip')
  foreach ($part in ($table.Keys | Sort-Object { - $table[$_][2] })) {
    $r = $table[$part]
    Write-Output ('{0,-36} {1,6} {2,14:N0} {3,14:N0}' -f $part, $r[0], $r[1], $r[2])
  }
  Write-Output ('{0,-36} {1,6} {2,14} {3,14:N0}' -f 'zip file', $files.Count, '', $zipSize)
  Write-Output ('Zip: {0} ({1:N0} bytes = {2:N3} GiB; limit 2 GiB = {3:N0} bytes)' -f $zipPath, $zipSize, ($zipSize / 1GB), $ZipLimit)
  if ($zipSize -ge $ZipLimit) {
    $hint = @()
    $keep = @($included)
    foreach ($d in $DropOrder) {
      if ($keep -contains $d) { $keep = @($keep | Where-Object { $_ -ne $d }); $hint += "  -BundleIds $($keep -join ',')" }
    }
    $hintText = if ($hint.Count -gt 0) { "Leave out optional parts, in this order (roto first, then dub-voice):`n$($hint -join "`n")" } else { 'Nothing optional is left to drop: make the program files smaller.' }
    Remove-Item -LiteralPath $zipPath -Force
    throw "the zip is $zipSize bytes, over GitHub's 2 GiB limit per release file ($ZipLimit bytes). $hintText"
  }
  $hash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
  [System.IO.File]::WriteAllText($shaPath, "$hash *$(Split-Path -Leaf $zipPath)`n", (New-Object System.Text.UTF8Encoding($false)))
  Copy-Item -LiteralPath $manifestPath -Destination $manifestBeside -Force
  Write-Output "SHA-256: $hash ($shaPath)"
  Write-Output "Manifest: $manifestBeside"
}
