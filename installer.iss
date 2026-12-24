[Setup]
AppName=Offline AI Voice Studio
AppVersion=1.0
DefaultDirName={autopf}\OfflineVoiceStudio
OutputDir=release
OutputBaseFilename=OfflineVoiceStudio_Setup
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
[Files]
Source: "dist\OfflineVoiceStudio\*"; DestDir: "{app}"; Flags: recursesubdirs
[Icons]
Name: "{autoprograms}\Offline AI Voice Studio"; Filename: "{app}\OfflineVoiceStudio.exe"
Name: "{autodesktop}\Offline AI Voice Studio"; Filename: "{app}\OfflineVoiceStudio.exe"
