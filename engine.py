"""Offline voice conversion with the kNN-VC (WavLM + HiFi-GAN) (CPU only)."""
import os, sys, json, subprocess, shutil, zipfile
os.environ["PYTORCH_JIT"] = "0"
from pathlib import Path
import numpy as np, soundfile as sf, imageio_ffmpeg, psutil

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
MODEL = BASE / "model"
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "OfflineVoiceStudio"
PROFILES, OUTPUTS, TEMP = DATA / "profiles", DATA / "outputs", DATA / "temp"
for d in (PROFILES, OUTPUTS, TEMP): d.mkdir(parents=True, exist_ok=True)
SR = 16000
_model = None

def ready():
    return all((MODEL / f).is_file() for f in ("wavlm.pt", "hifigan.pt"))

def ffmpeg(*args):
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *map(str, args)],
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode: raise ValueError("This audio file is invalid or unsupported.")

def load(path, max_sec=None):
    tmp = TEMP / "decode.wav"
    ffmpeg("-i", path, "-ac", 1, "-ar", SR, tmp)
    a = sf.read(tmp, dtype="float32")[0]; tmp.unlink()
    if len(a) < SR: raise ValueError("Audio is shorter than 1 second.")
    if max_sec and len(a) > max_sec * SR:
        raise ValueError(f"Audio is longer than the {max_sec} s limit (see Settings).")
    return a

def quality(path):
    a = load(path); sec = len(a) / SR; notes = []
    if sec < 30: notes.append("short (2-5 min total is better)")
    if np.sqrt(np.mean(a * a)) < 0.02: notes.append("very quiet")
    if np.mean(np.abs(a) > 0.99) > 0.001: notes.append("clipped/distorted")
    return f"{sec:.0f} s: " + (", ".join(notes) or "level and length OK (noise is not checked)")

def model():
    global _model
    if _model: return _model
    if not ready(): raise RuntimeError("Voice model is not installed. Please reinstall the app.")
    if psutil.virtual_memory().available < 1000 * 2**20: raise MemoryError
    import torch
    from wavlm.WavLM import WavLM, WavLMConfig
    from hifigan.models import Generator
    from hifigan.utils import AttrDict
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) or 2))
    ck = torch.load(str(MODEL / "wavlm.pt"), map_location="cpu", mmap=True, weights_only=False)
    ck["cfg"]["encoder_layers"] = 6  # only layers 1-6 are used; skips most of the model
    wavlm = WavLM(WavLMConfig(ck["cfg"]))
    result = wavlm.load_state_dict(ck["model"], strict=False, assign=True)
    if result.missing_keys: raise RuntimeError("The voice model file is corrupt or incompatible.")
    wavlm.eval()
    h = AttrDict(json.loads((BASE / "hifigan" / "config_v1_wavlm.json").read_text()))
    voc = Generator(h)
    voc.load_state_dict(torch.load(MODEL / "hifigan.pt", map_location="cpu", weights_only=False)["generator"])
    voc.eval(); voc.remove_weight_norm()
    _model = (wavlm, voc)
    return _model

def features(a):
    """One 1024-value WavLM (layer 6) vector per 20 ms of audio."""
    import torch
    with torch.inference_mode():
        return model()[0].extract_features(torch.from_numpy(a)[None], output_layer=6,
                                           ret_layer_results=False)[0][0]

def trim_silence(a):
    frames = a[:len(a) // 320 * 320].reshape(-1, 320)
    level = np.sqrt((frames ** 2).mean(1))
    return frames[level > max(0.004, 0.05 * np.percentile(level, 95))].reshape(-1)

def create_profile(name, files):
    name = "".join(c for c in name if c.isalnum() or c in " _-").strip()
    if not name or not files: raise ValueError("Enter a name and add at least one recording.")
    folder = PROFILES / name
    if folder.exists(): raise ValueError("A profile with this name already exists.")
    audio = trim_silence(np.concatenate([load(f, 600) for f in files]))[:600 * SR]
    if len(audio) < 10 * SR: raise ValueError("Add at least 10 seconds of speech (2-5 minutes is much better).")
    audio = audio / max(1e-4, np.abs(audio).max()) * 0.95
    bank = np.concatenate([features(audio[i:i + 10 * SR]).numpy().astype("float16")
                           for i in range(0, len(audio), 10 * SR) if len(audio) - i >= SR])
    folder.mkdir()
    np.save(folder / "se.npy", bank)
    sf.write(folder / "preview.wav", audio[:8 * SR], SR)

HOP = 160

def gate(source, output, floor_db=-30):
    n = len(output)
    src = np.pad(source[:n], (0, max(0, n - len(source))))
    blocks = np.pad(src, (0, -n % HOP)).reshape(-1, HOP)
    db = 20 * np.log10(np.sqrt((blocks ** 2).mean(1)) + 1e-7)
    speech = db > max(-55, np.percentile(db, 95) - 35)
    # keep 60 ms around speech so word starts and endings are not cut
    speech = np.convolve(speech, np.ones(13), "same") > 0
    gain = np.where(speech, 1.0, 10 ** (floor_db / 20))
    gain = np.convolve(np.pad(gain, 3, mode="edge"), np.ones(7) / 7, "valid")  # 70 ms fades
    t = np.arange(len(gain)) * HOP + HOP // 2
    return (output * np.interp(np.arange(n), t, gain)).astype("float32"), speech

def convert(source, profile, similarity=1.0, pitch=0, max_sec=60, chunk_sec=10, progress=lambda p: None):
    import torch
    import torch.nn.functional as F
    bank = np.load(PROFILES / profile / "se.npy")
    if bank.ndim != 2 or bank.shape[1] != 1024:
        raise ValueError("This profile was made by the old version. Delete it and create it again.")
    audio = load(source, max_sec)
    bank = torch.from_numpy(bank).float()
    keys = F.normalize(bank, dim=1)
    size = chunk_sec * SR
    parts, i = [], 0
    while i < len(audio):
        end = len(audio) if len(audio) - i < size + SR else i + size
        parts.append(audio[i:end]); i = end
    out = []
    for k, part in enumerate(parts):
        q = features(part)
        near = (F.normalize(q, dim=1) @ keys.T).topk(min(4, len(bank)), dim=1).indices
        mix = similarity * bank[near].mean(1) + (1 - similarity) * q
        with torch.inference_mode():
            y = model()[1](mix[None])[0, 0].numpy()
        out.append(np.pad(y[:len(part)], (0, max(0, len(part) - len(y)))))
        progress(int(100 * (k + 1) / len(parts)))
    out = np.concatenate(out)
    out = gate(audio, out)[0]  # silence stays silent
    result = OUTPUTS / f"{profile}_{len(list(OUTPUTS.glob('*.wav'))) + 1:03d}.wav"
    while result.exists(): result = result.with_stem(result.stem + "_new")
    raw = TEMP / "raw.wav"
    sf.write(raw, np.clip(out, -1, 1), SR)
    if pitch:
        f = 2 ** (pitch / 12)
        ffmpeg("-i", raw, "-af", f"asetrate={int(SR * f)},aresample={SR},atempo={SR / int(SR * f)}", result)
        raw.unlink()
    else:
        shutil.move(raw, result)
    return result

def export_profile(name, dest):
    with zipfile.ZipFile(dest, "w") as z:
        for f in ("se.npy", "preview.wav"): z.write(PROFILES / name / f, f)

def import_profile(path):
    folder = PROFILES / Path(path).stem
    if folder.exists(): raise ValueError("A profile with this name already exists.")
    with zipfile.ZipFile(path) as z:
        files = {f: z.read(f) for f in ("se.npy", "preview.wav")}
    folder.mkdir()
    for f, b in files.items(): (folder / f).write_bytes(b)
