#ifndef AppVersion
  #error AppVersion is required
#endif
#ifndef SourceDir
  #error SourceDir is required
#endif
#ifndef ReleaseDir
  #error ReleaseDir is required
#endif

[Setup]
AppId={{B5D66F6D-7A2B-4C46-8EF6-62853DAAC4B5}
AppName=DOSBox Voice
AppVersion={#AppVersion}
AppPublisher=DOSBox Voice
AppPublisherURL=https://github.com/flesrouy/dosbox-voice
DefaultDirName={localappdata}\Programs\DOSBox Voice
DisableDirPage=yes
DefaultGroupName=DOSBox Voice
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#ReleaseDir}
OutputBaseFilename=DOSBox-Voice-{#AppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\DOSBox Voice.exe
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
Name: "{localappdata}\dosbox-voice"; Flags: uninsneveruninstall

[Icons]
Name: "{group}\DOSBox Voice"; Filename: "{app}\DOSBox Voice.exe"; WorkingDir: "{app}"
Name: "{group}\DOSBox Voice data"; Filename: "{localappdata}\dosbox-voice"
Name: "{group}\Uninstall DOSBox Voice"; Filename: "{uninstallexe}"
Name: "{userdesktop}\DOSBox Voice"; Filename: "{app}\DOSBox Voice.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\DOSBox Voice.exe"; Description: "Launch DOSBox Voice"; Flags: nowait postinstall skipifsilent unchecked
