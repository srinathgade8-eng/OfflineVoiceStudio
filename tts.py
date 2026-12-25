"""Offline text to speech (Piper voices run by sherpa-onnx)."""
import re
import soundfile as sf
import engine

VOICES = {"English": "tts_en", "Hindi": "tts_hi"}

def speak(text, language="English", speed=1.0):
    """Returns the path of a WAV file that reads the text in the plain voice."""
    text = " ".join(re.sub(r"\[[^\]]*\]", " ", text).split())  # [tags] are never read aloud
    if not text: raise ValueError("Type some text first.")
    if len(text) > 3000: raise ValueError("Please use 3000 characters or fewer at a time.")
    if re.search("[\u0c00-\u0c7f]", text): raise ValueError("Telugu text is not supported yet.")
    hindi = bool(re.search("[\u0900-\u097f]", text))
    if hindi != (language == "Hindi"):
        raise ValueError("Choose the language that matches your text (Hindi must be in Devanagari).")
    folder = engine.MODEL / VOICES[language]
    onnx = next(folder.glob("*.onnx"), None)
    if not onnx: raise RuntimeError("The text voice is not installed. Please reinstall the app.")
    import sherpa_onnx
    config = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(onnx), lexicon="", tokens=str(folder / "tokens.txt"), data_dir=str(folder / "espeak-ng-data")),
        num_threads=2))
    audio = sherpa_onnx.OfflineTts(config).generate(text, sid=0, speed=speed)
    if not len(audio.samples): raise RuntimeError("No speech was produced for this text.")
    path = engine.OUTPUTS / f"text_{len(list(engine.OUTPUTS.glob('text_*.wav'))) + 1:03d}.wav"
    while path.exists(): path = path.with_stem(path.stem + "_new")
    sf.write(path, audio.samples, audio.sample_rate)
    return path
