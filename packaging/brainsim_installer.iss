; Inno Setup script for BrainSim frozen build
; ------------------------------------------------------------
; Place this file in: <repo>\packaging\brainsim_installer.iss
; Build PyInstaller first (from repo root):
;   pyinstaller --clean -y packaging\pyinstaller.spec
; Then compile this script with Inno Setup (ISCC.exe).

#define MyAppName        "BrainSim"
#define MyAppExeName     "brainsim.exe"
#define MyAppPublisher   "BrainSim Project"
#define MyAppURL         "https://example.invalid/"  ; replace if you have a real homepage
#define MyAppVersion     "0.1.0"                     ; keep in sync with pyproject.toml if desired

; --- Important: paths are relative to this .iss file (packaging\...) ---
; Detect whether PyInstaller built ONEFILE (..\dist\brainsim.exe) or
; ONEDIR (..\dist\brainsim\brainsim.exe)
#if FileExists("..\dist\brainsim.exe")
  #define BuildMode "onefile"
#elif FileExists("..\dist\brainsim\brainsim.exe")
  #define BuildMode "onedir"
#else
  #error "PyInstaller output not found. Expected ..\dist\brainsim.exe or ..\dist\brainsim\brainsim.exe. Run PyInstaller first."
#endif

[Setup]
AppId={{B8C6B9E4-2F0C-4E53-9A1E-7C2D3B5F67B1}}
AppName={#MyAppName}
SetupIconFile=..\packaging\brainsim.ico
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}

DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}

Compression=lzma2
SolidCompression=yes

PrivilegesRequired=admin
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64

OutputDir=..\dist_installer
OutputBaseFilename=BrainSim_Setup

WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"; Flags: unchecked
Name: "startmenuicon"; Description: "Create a Start Menu shortcut"; GroupDescription: "Shortcuts:"; Flags: checkedonce

[Files]
Source: "..\packaging\brainsim.ico"; DestDir: "{app}"; DestName: "brainsim.ico"; Flags: ignoreversion
Source: "..\packaging\brainsim.png"; DestDir: "{app}"; DestName: "brainsim.png"; Flags: ignoreversion
#if BuildMode == "onefile"
; ONEFILE: copy single EXE
Source: "..\dist\brainsim.exe"; DestDir: "{app}"; DestName: "{#MyAppExeName}"; Flags: ignoreversion
#else
; ONEDIR: copy the entire folder contents (including _internal)
Source: "..\dist\brainsim\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
#endif

; Optional LICENSE (won't fail if missing)
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: startmenuicon; IconFilename: "{app}\brainsim.ico"
Name: "{commondesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; IconFilename: "{app}\brainsim.ico"

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent