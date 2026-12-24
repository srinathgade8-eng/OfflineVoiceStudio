"""Offline voice conversion with the OpenVoice V2 tone color converter (CPU only)."""
import os, sys, json, subprocess, shutil, zipfile
os.environ["PYTORCH_JIT"] = "0"  # required inside a frozen exe
from pathlib import Path
import numpy as np, soundfile as sf, imageio_ffmpeg, psutil

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
MODEL = BASE / "model"
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "OfflineVoiceStudio"
PROFILES, OUTPUTS, TEMP = DATA / "profiles", DATA / "outputs", DATA / "temp"
for d in (PROFILES, OUTPUTS, TEMP): d.mkdir(parents=True, exist_ok=True)
SR = 22050
_model = None

def ready():
    return all((MODEL / f).is_file() for f in ("config.json", "checkpoint.pth"))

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
    if sec < 10: notes.append("short (10-60 s is better)")
    if np.sqrt(np.mean(a * a)) < 0.02: notes.append("very quiet")
    if np.mean(np.abs(a) > 0.99) > 0.001: notes.append("clipped/distorted")
    return f"{sec:.0f} s: " + (", ".join(notes) or "level and length OK (noise is not checked)")

def model():
    global _model
    if _model: return _model
    if not ready(): raise RuntimeError("Voice model is not installed. Please reinstall the app.")
    if psutil.virtual_memory().available < 700 * 2**20:
        raise MemoryError
    import torch
    from openvoice.models import SynthesizerTrn
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) or 2))
    cfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    d = cfg["data"]
    net = SynthesizerTrn(0, d["filter_length"] // 2 + 1, n_speakers=d["n_speakers"], **cfg["model"]).eval()
    state = torch.load(MODEL / "checkpoint.pth", map_location="cpu")["model"]
    missing, _ = net.load_state_dict(state, strict=False)
    if missing: raise RuntimeError("The voice model file is corrupt or incompatible.")
    _model = (net, d)
    return _model

def spectrum(a):
    import torch
    net, d = model()
    n, hop, win = d["filter_length"], d["hop_length"], d["win_length"]
    y = torch.nn.functional.pad(torch.from_numpy(a)[None, None], ((n - hop) // 2,) * 2, "reflect")[0]
    s = torch.stft(y, n, hop, win, torch.hann_window(win), center=False, return_complex=True)
    return torch.sqrt(s.abs() ** 2 + 1e-6)

def embed(a):
    """Speaker embedding, averaged over 10 s pieces to limit memory."""
    import torch
    net, _ = model()
    pieces = [a[i:i + 10 * SR] for i in range(0, len(a), 10 * SR)]
    pieces = [p for p in pieces if len(p) >= SR] or [a]
    with torch.inference_mode():
        return torch.stack([net.ref_enc(spectrum(p).transpose(1, 2)).unsqueeze(-1) for p in pieces]).mean(0)

def create_profile(name, files):
    name = "".join(c for c in name if c.isalnum() or c in " _-").strip()
    if not name or not files: raise ValueError("Enter a name and add at least one recording.")
    folder = PROFILES / name
    if folder.exists(): raise ValueError("A profile with this name already exists.")
    audio = np.concatenate([load(f, 120) for f in files])
    se = embed(audio).numpy()
    folder.mkdir()
    np.save(folder / "se.npy", se)
    sf.write(folder / "preview.wav", audio[:8 * SR], SR)

def convert(source, profile, similarity=1.0, pitch=0, max_sec=60, chunk_sec=15, progress=lambda p: None):
    import torch
    net, d = model()
    audio = load(source, max_sec)
    target = torch.from_numpy(np.load(PROFILES / profile / "se.npy"))
    src = embed(audio)
    tgt = src + similarity * (target - src)
    size, lap = chunk_sec * SR, SR // 2
    out, weight = np.zeros(len(audio), "float32"), np.zeros(len(audio), "float32")
    starts = range(0, max(1, len(audio) - lap), size - lap)
    for k, i in enumerate(starts):
        part = audio[i:i + size]
        with torch.inference_mode():
            spec = spectrum(part)
            y = net.voice_conversion(spec, torch.LongTensor([spec.size(-1)]), src, tgt, tau=0.3)[0][0, 0].numpy()
        y = np.pad(y[:len(part)], (0, max(0, len(part) - len(y))))
        w = np.ones(len(part), "float32"); n = min(lap, len(part))
        if i: w[:n] = np.linspace(0.001, 1, n)
        if i + size < len(audio): w[-n:] *= np.linspace(1, 0.001, n)
        out[i:i + len(part)] += y * w; weight[i:i + len(part)] += w
        progress(int(100 * (k + 1) / len(starts)))
    result = OUTPUTS / f"{profile}_{len(list(OUTPUTS.glob('*.wav'))) + 1:03d}.wav"
    while result.exists(): result = result.with_stem(result.stem + "_new")
    raw = TEMP / "raw.wav"
    sf.write(raw, np.clip(out / np.maximum(weight, 1e-6), -1, 1), SR)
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
