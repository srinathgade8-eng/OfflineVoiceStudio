OFFLINE AI VOICE STUDIO

BUILD THE INSTALLER (once, needs internet; the build runs on GitHub, not your PC)
1. Create a free account at github.com and a new repository.
2. Unzip this source and upload everything, keeping folders (GitHub Desktop is easiest).
   .github/workflows/build.yml must be included.
3. Open the Actions tab, wait for "Build Windows installer" to turn green.
4. Open that run, download the OfflineVoiceStudio_Setup artifact, unzip, run the Setup.exe.
   The model is inside the installer, so no separate model pack is needed.
   Windows may warn about an unsigned app: More info > Run anyway.

USE
1. Create Profile: name it, add or record 2-5 min of clean speech, tick consent, Create.
2. Convert: upload source, choose voice, Convert, Play, Export.
Profiles can be renamed, deleted, imported and exported in Voice Library.

LIMITS
- This is zero-shot conversion: it matches tone/timbre, not accent or speaking style.
  Likeness is approximate. Indian languages, including Telugu, are untested.
- No model training and no RVC model import.
- Close browsers before converting on 4 GB RAM.

TROUBLESHOOTING
- "Not enough free RAM": close programs, lower Chunk size in Settings.
- No microphone: allow microphone access in Windows Privacy settings.
- Other errors: see %LOCALAPPDATA%\OfflineVoiceStudio\app.log
- Red build: copy the failed step's log and send it to me.

Model and code: kNN-VC by Baas et al., MIT License. Recreate old voice profiles after updating.
