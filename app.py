import sys, shutil, logging
import numpy as np, sounddevice as sd, soundfile as sf
from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtGui import QPainter, QColor
from PySide6.QtWidgets import *
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
import engine, tts

logging.basicConfig(filename=engine.DATA / "app.log", level=logging.INFO)
AUDIO = "Audio (*.wav *.mp3 *.flac *.m4a)"
STYLE = """QWidget{background:#14161c;color:#e8e8ee;font-size:14px}
QPushButton{background:#6c5ce7;border:0;border-radius:8px;padding:9px 16px}
QPushButton:disabled{background:#333}
QListWidget,QLineEdit,QComboBox,QSpinBox{background:#1e2129;border:1px solid #333845;border-radius:6px;padding:5px}
#side{background:#1b1e26;font-size:15px} #side::item{padding:14px}"""

class Job(QThread):
    ok, fail, progress = Signal(object), Signal(str), Signal(int)
    def __init__(self, fn): super().__init__(); self.fn = fn
    def run(self):
        try: self.ok.emit(self.fn(self.progress.emit))
        except Exception as e:
            logging.exception("job")
            low = isinstance(e, MemoryError) or "alloc" in str(e).lower()
            self.fail.emit("Not enough free RAM. Close other programs (especially browsers) and try a shorter clip."
                           if low else str(e) if isinstance(e, (ValueError, RuntimeError))
                           else "Something went wrong. Details are in app.log.")

class Wave(QWidget):
    def __init__(self): super().__init__(); self.peaks = []; self.setMinimumHeight(70)
    def show_file(self, path):
        a = engine.load(path)
        self.peaks = [float(np.abs(c).max()) for c in np.array_split(a, 300)]; self.update()
    def paintEvent(self, _):
        p = QPainter(self); p.setPen(QColor("#8f7cff")); h = self.height() / 2
        for i, v in enumerate(self.peaks):
            x = int(i * self.width() / len(self.peaks)); p.drawLine(x, int(h - v * h), x, int(h + v * h))

class Main(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("Offline AI Voice Studio"); self.resize(920, 620)
        self.job = self.source = self.result = self.stream = None; self.files = []
        self.player = QMediaPlayer(); self.output = QAudioOutput(); self.player.setAudioOutput(self.output)
        root = QWidget(); row = QHBoxLayout(root); self.setCentralWidget(root)
        nav = QListWidget(objectName="side"); nav.setFixedWidth(200); pages = QStackedWidget()
        row.addWidget(nav); row.addWidget(pages)
        def page(title, *widgets):
            w = QWidget(); v = QVBoxLayout(w); v.addWidget(QLabel(f"<h2>{title}</h2>"))
            for x in widgets: v.addLayout(x) if isinstance(x, QLayout) else v.addWidget(x)
            v.addStretch(); nav.addItem(title); pages.addWidget(w)
        def button(text, fn):
            b = QPushButton(text); b.clicked.connect(lambda: self.safe(fn)); return b
        def bar(*items):
            h = QHBoxLayout()
            for x in items: h.addWidget(x)
            return h

        status = "● OFFLINE READY" if engine.ready() else "● Voice model missing"
        page("Dashboard", QLabel("<h1>🎙 Offline AI Voice Studio</h1>"), QLabel(status),
             button("Create Voice Profile", lambda: nav.setCurrentRow(1)),
             button("Text to Speech", lambda: nav.setCurrentRow(5)),
             button("Voice Conversion", lambda: nav.setCurrentRow(2)),
             button("My Voice Library", lambda: nav.setCurrentRow(3)),
             button("Settings", lambda: nav.setCurrentRow(4)))

        self.name = QLineEdit(placeholderText="Profile name"); self.clips = QListWidget()
        self.rec = button("● Record", self.record)
        self.create = button("Create profile", self.make_profile)
        self.consent = QCheckBox("This is my voice, or I have permission to use it")
        page("Create Profile", self.name, self.clips,
             bar(button("Add files", self.add_files), self.rec, button("▶ Preview", self.preview_clip),
                 button("Remove", self.remove_clip)), self.consent, self.create)

        self.src_label = QLabel("No source audio"); self.wave = Wave(); self.voice = QComboBox()
        self.similarity = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=100)
        self.pitch = QSpinBox(minimum=-12, maximum=12, suffix=" semitones")
        self.go = button("CONVERT VOICE", self.convert); self.bar = QProgressBar()
        page("Convert", button("1. Upload source audio", self.pick_source), self.src_label, self.wave,
             QLabel("2. Target voice"), self.voice, QLabel("3. Similarity to target"), self.similarity,
             QLabel("Pitch"), self.pitch, self.go, self.bar,
             bar(button("▶ Play result", lambda: self.play(self.result)), button("■ Stop", self.player.stop),
                 button("Export WAV / MP3", self.export)))

        self.library = QListWidget()
        page("Voice Library", self.library,
             bar(button("▶ Preview", lambda: self.play(engine.PROFILES / self.selected() / "preview.wav")),
                 button("Rename", self.rename), button("Delete", self.delete)),
             bar(button("Import", self.import_), button("Export", self.export_)))

        self.limit = QSpinBox(minimum=10, maximum=600, value=60, suffix=" s")
        self.chunk = QSpinBox(minimum=5, maximum=30, value=10, suffix=" s")
        page("Settings", QLabel("Maximum source length (long clips are slow on CPU)"), self.limit,
             QLabel("Chunk size (lower uses less RAM)"), self.chunk, QLabel(f"Data folder: {engine.DATA}"))
        self.text = QPlainTextEdit(placeholderText="Type or paste your text here"); self.text.setMinimumHeight(180)
        self.lang = QComboBox(); self.lang.addItems(list(tts.VOICES))
        self.text_voice = QComboBox()
        self.speed = QDoubleSpinBox(minimum=0.6, maximum=1.6, singleStep=0.1, value=1.0, suffix=" x")
        self.say = button("GENERATE SPEECH", self.generate)
        page("Type Text", self.text, QLabel("Language of the text"), self.lang, QLabel("Voice"), self.text_voice,
             QLabel("Speed"), self.speed, self.say,
             bar(button("▶ Play result", lambda: self.play(self.result)), button("■ Stop", self.player.stop),
                 button("Export WAV / MP3", self.export)))
        nav.currentRowChanged.connect(pages.setCurrentIndex); nav.setCurrentRow(0); self.refresh()

    def safe(self, fn):
        try: fn()
        except Exception as e:
            logging.exception("ui"); QMessageBox.warning(self, "Problem", str(e))

    def run(self, fn, done):
        if self.job and self.job.isRunning(): raise RuntimeError("Please wait for the current task to finish.")
        for b in (self.go, self.create, self.say): b.setEnabled(False)
        self.job = Job(fn); self.job.ok.connect(done); self.job.progress.connect(self.bar.setValue)
        self.job.fail.connect(lambda m: QMessageBox.warning(self, "Problem", m))
        self.job.finished.connect(lambda: ([b.setEnabled(True) for b in (self.go, self.create, self.say)],
                                           self.statusBar().clearMessage()))
        self.statusBar().showMessage("Working… the first run loads the model."); self.job.start()

    def play(self, path):
        if not path: raise ValueError("Nothing to play yet.")
        self.player.setSource(QUrl()); self.player.setSource(QUrl.fromLocalFile(str(path))); self.player.play()

    def add_clip(self, f):
        note = engine.quality(f); self.files.append(f); self.clips.addItem(f"{f}  —  {note}")
    def add_files(self):
        for f in QFileDialog.getOpenFileNames(self, "Recordings", "", AUDIO)[0]: self.add_clip(f)
    def record(self):
        if not self.stream:
            self.frames = []
            self.stream = sd.InputStream(samplerate=engine.SR, channels=1,
                                         callback=lambda d, *_: self.frames.append(d.copy()))
            self.stream.start(); self.rec.setText("■ Stop recording")
        else:
            self.stream.stop(); self.stream.close(); self.stream = None; self.rec.setText("● Record")
            f = engine.DATA / f"recording_{len(list(engine.DATA.glob('recording_*.wav'))) + 1}.wav"
            sf.write(f, np.concatenate(self.frames), engine.SR); self.add_clip(str(f))
    def preview_clip(self):
        i = self.clips.currentRow(); self.play(self.files[i] if i >= 0 else None)
    def remove_clip(self):
        i = self.clips.currentRow()
        if i >= 0: self.files.pop(i); self.clips.takeItem(i)
    def make_profile(self):
        if not self.consent.isChecked(): raise ValueError("Please confirm you have permission to use this voice.")
        name, files = self.name.text(), list(self.files)
        def done(_):
            self.refresh(); self.files.clear(); self.clips.clear()
            QMessageBox.information(self, "Done", "Voice profile saved.")
        self.run(lambda p: engine.create_profile(name, files), done)

    def refresh(self):
        names = sorted(p.name for p in engine.PROFILES.iterdir() if (p / "se.npy").exists())
        for w in (self.voice, self.library): w.clear(); w.addItems(names)
        self.text_voice.clear(); self.text_voice.addItems(["Plain voice"] + names)
    def selected(self):
        item = self.library.currentItem()
        if not item: raise ValueError("Select a profile first.")
        return item.text()
    def rename(self):
        old = self.selected(); new, ok = QInputDialog.getText(self, "Rename", "New name", text=old)
        new = "".join(c for c in new if c.isalnum() or c in " _-").strip()
        if ok and new: (engine.PROFILES / old).rename(engine.PROFILES / new); self.refresh()
    def delete(self):
        name = self.selected()
        if QMessageBox.question(self, "Delete", f"Delete {name}?") == QMessageBox.Yes:
            self.player.setSource(QUrl()); shutil.rmtree(engine.PROFILES / name); self.refresh()
    def import_(self):
        f = QFileDialog.getOpenFileName(self, "Import", "", "Voice profile (*.ovprofile)")[0]
        if f: engine.import_profile(f); self.refresh()
    def export_(self):
        name = self.selected()
        f = QFileDialog.getSaveFileName(self, "Export", name + ".ovprofile", "Voice profile (*.ovprofile)")[0]
        if f: engine.export_profile(name, f)

    def pick_source(self):
        f = QFileDialog.getOpenFileName(self, "Source", "", AUDIO)[0]
        if f: self.wave.show_file(f); self.source = f; self.src_label.setText(f)
    def convert(self):
        if not self.source or not self.voice.currentText(): raise ValueError("Choose source audio and a voice.")
        args = (self.source, self.voice.currentText(), self.similarity.value() / 100,
                self.pitch.value(), self.limit.value(), self.chunk.value())
        def done(path): self.result = path; self.wave.show_file(path)
        self.bar.setValue(0); self.run(lambda p: engine.convert(*args, progress=p), done)
    def generate(self):
        text, lang, speed = self.text.toPlainText(), self.lang.currentText(), self.speed.value()
        use = self.text_voice.currentIndex() > 0; name = self.text_voice.currentText(); chunk = self.chunk.value()
        def work(progress):
            path = tts.speak(text, lang, speed)
            return engine.convert(path, name, max_sec=600, chunk_sec=chunk, progress=progress) if use else path
        def done(path):
            self.result = path; QMessageBox.information(self, "Done", "Speech is ready. Press Play result.")
        self.run(work, done)
    def export(self):
        if not self.result: raise ValueError("Convert something first.")
        f = QFileDialog.getSaveFileName(self, "Export", self.result.name, "WAV (*.wav);;MP3 (*.mp3)")[0]
        if f: engine.ffmpeg("-i", self.result, "-b:a", "160k", f)

def selftest(ref, src):
    """Build check: a real conversion using the bundled model."""
    name = "selftest"
    shutil.rmtree(engine.PROFILES / name, ignore_errors=True)
    engine.create_profile(name, [ref])
    out = engine.convert(src, name, max_sec=600)
    assert np.abs(sf.read(out)[0]).max() > 0.01, "silent output"
    engine.ffmpeg("-i", out, engine.TEMP / "selftest.mp3")
    out.unlink()
    for lang, text in (("Telugu", "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02"), ("English", "This is a test."), ("Hindi", "\u0928\u092e\u0938\u094d\u0924\u0947")):
        engine.convert(tts.speak(text, lang), name).unlink()
    shutil.rmtree(engine.PROFILES / name)

if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        try: selftest(*sys.argv[2:4])
        except Exception: logging.exception("selftest"); sys.exit(1)
        sys.exit(0)
    app = QApplication(sys.argv); app.setStyleSheet(STYLE); w = Main(); w.show(); sys.exit(app.exec())
