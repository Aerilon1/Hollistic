; The Hollistic installer (Inno Setup 6). Run build-installer.ps1: it checks the staged folder
; and passes these in.
;   StageDir  a finished portable folder (make-portable.ps1 -Out)
;   OutDir    where the installer goes
;   AppVer    the version from Cargo.toml
;
; An installed copy has no portable.txt, so settings go to %APPDATA%\Hollistic and caches and logs
; to %LOCALAPPDATA%\Hollistic (crates/host/src/app_dirs.rs). Uninstalling removes the program and
; leaves both, like most editors: a reinstall finds the settings and downloaded models again.
#ifndef StageDir
  #error Pass /DStageDir=<portable folder> (build-installer.ps1 does)
#endif
#ifndef OutDir
  #error Pass /DOutDir=<folder>
#endif
#ifndef AppVer
  #error Pass /DAppVer=<version>
#endif

[Setup]
; Never change AppId: it is how an update finds the copy it replaces.
AppId={{7C0F0F6B-5C7E-4E52-9B0B-3E7B4B7D2A61}
AppName=Hollistic
AppVersion={#AppVer}
AppVerName=Hollistic {#AppVer}
AppPublisher=The Hollistic contributors
VersionInfoVersion={#AppVer}
DefaultDirName={autopf}\Hollistic
DefaultGroupName=Hollistic
DisableProgramGroupPage=yes
; For this account only by default: no administrator prompt.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile={#StageDir}\LICENSE-MIT
SetupIconFile=..\..\assets\app-icon\effectcraft.ico
UninstallDisplayIcon={app}\effectcraft.exe
UninstallDisplayName=Hollistic
WizardStyle=modern
; An update asks to close a running editor instead of failing on its files.
CloseApplications=yes
RestartApplications=no
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
OutputDir={#OutDir}
OutputBaseFilename=Hollistic-{#AppVer}-Setup

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; portable.txt would keep settings beside the program; HollisticData, logs and caches are a
; person's own data and never ship.
Source: "{#StageDir}\*"; DestDir: "{app}"; Excludes: "\portable.txt,\Hollistic.portable,\README.txt,\HollisticData,*.log,*.part,*.pdb"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "README-installed.txt"; DestDir: "{app}"; DestName: "README.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Hollistic"; Filename: "{app}\effectcraft.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Hollistic"; Filename: "{app}\effectcraft.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\effectcraft.exe"; Description: "{cm:LaunchProgram,Hollistic}"; Flags: nowait postinstall skipifsilent
