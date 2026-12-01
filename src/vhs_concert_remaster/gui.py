"""Desktop GUI (PySide6 / Qt): open a recording, run the five stages, mix live, A/B, render, export."""

from __future__ import annotations

import copy
import json
import os
import sys
import traceback
import zipfile
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QVBoxLayout, QWidget,
)  # fmt: skip

from . import __version__, audio_io
from .audio_io import TARGET_SR
from .presets import (
    PRESETS, RemasterConfig, apply_mix, config_from_mix, use_reference, get_preset, list_mixes, load_mix, mixes_dir, save_mix, select_stems,
)  # fmt: skip

from .views import ACCENT, FAMILY_COLORS, SEND_BACK, SEND_FRONT, StageView, TracksView, icon_for  # noqa: F401  (re-exported)

MEDIA_FILTER = ("Audio, video and CUE sheets (" + " ".join(f"*{s}" for s in sorted(audio_io.AUDIO_SUFFIXES | audio_io.VIDEO_SUFFIXES | {".cue"}))
                + ");;All files (*)")  # fmt: skip


def fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


class Worker(QThread):
    """Runs ``fn(progress)`` off the GUI thread."""

    progress = Signal(float, str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            self.succeeded.emit(self._fn(lambda fraction, message: self.progress.emit(float(fraction), str(message))))
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc) or type(exc).__name__)


class LabeledSlider(QWidget):
    """A slider with a caption and a formatted value, mapping integer ticks to a float range."""

    changed = Signal(float)

    def __init__(self, caption: str, lo: float, hi: float, step: float, value: float, fmt: Callable[[float], str], caption_width: int = 70):
        super().__init__()
        self._lo, self._step, self._fmt = lo, step, fmt
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel(caption)
        label.setFixedWidth(caption_width)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, int(round((hi - lo) / step)))
        self.slider.setAccessibleName(caption)
        self.readout = QLabel()
        self.readout.setFixedWidth(58)
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(label)
        row.addWidget(self.slider, 1)
        row.addWidget(self.readout)
        self.set_value(value)
        self.slider.valueChanged.connect(self._on_change)

    def value(self) -> float:
        return self._lo + self.slider.value() * self._step

    def set_value(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round((value - self._lo) / self._step)))
        self.slider.blockSignals(False)
        self.readout.setText(self._fmt(self.value()))

    def _on_change(self) -> None:
        self.readout.setText(self._fmt(self.value()))
        self.changed.emit(self.value())


def _toggle(text: str, tip: str, color: str) -> QPushButton:
    button = QPushButton(text)
    button.setCheckable(True)
    button.setFixedSize(30, 24)
    button.setToolTip(tip)
    button.setAccessibleName(tip)
    button.setStyleSheet(f"QPushButton:checked {{ background: {color}; color: white; font-weight: bold; }}")
    return button


def _register_text(v: float) -> str:
    return "off" if abs(v) < 0.025 else f"low {'L' if v < 0 else 'R'} {abs(v) * 100:.0f}%"


def _strip_box(title: str, icon: str = "", color: str | None = None) -> tuple[QGroupBox, QVBoxLayout, QPushButton, QPushButton]:
    box = QGroupBox()
    box.setMinimumWidth(205)
    box.setObjectName("strip")
    layout = QVBoxLayout(box)
    head = QHBoxLayout()
    if color:
        chip = QFrame()
        chip.setFixedSize(5, 22)
        chip.setStyleSheet(f"background: {color}; border-radius: 2px;")
        head.addWidget(chip)
    if icon:
        from .views import emoji_font

        glyph = QLabel(icon)
        glyph.setFont(emoji_font(19))
        head.addWidget(glyph)
    name = QLabel(title)
    font = QFont(name.font())
    font.setBold(True)
    font.setPointSizeF(font.pointSizeF() + 1)
    name.setFont(font)
    solo, mute = _toggle("S", f"Solo {title}", "#b8860b"), _toggle("M", f"Mute {title}", "#b3261e")
    head.addWidget(name, 1)
    head.addWidget(solo)
    head.addWidget(mute)
    layout.addLayout(head)
    return box, layout, solo, mute


def _pan_text(v: float) -> str:
    return "C" if abs(v) < 0.005 else f"{'L' if v < 0 else 'R'} {abs(v) * 100:.0f}%"


class MainWindow(QMainWindow):
    def __init__(self, models_dir: Path, output_dir: Path, device: str = "auto"):
        super().__init__()
        self.models_dir, self.output_dir, self.device = Path(models_dir), Path(output_dir), device
        self.cfg: RemasterConfig | None = None
        self.player = None  # engine.Player
        self.worker: Worker | None = None
        self.input_path: Path | None = None
        self._stale = False
        self.setWindowTitle(f"VHS Concert Remaster {__version__}")
        self.setAcceptDrops(True)
        self.resize(1240, 900)

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setSpacing(10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)

        outer.addWidget(self._build_source())
        outer.addWidget(self._build_progress())
        self.mix_box = self._build_mixer()
        outer.addWidget(self.mix_box)
        self.report_box = QGroupBox("Report")
        report_layout = QVBoxLayout(self.report_box)
        self.report_label = QLabel("No recording processed yet.")
        self.report_label.setWordWrap(True)
        self.report_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        report_layout.addWidget(self.report_label)
        outer.addWidget(self.report_box)
        outer.addStretch(1)
        self.mix_box.setEnabled(False)

        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self.ir_timer = QTimer(self)
        self.ir_timer.setSingleShot(True)
        self.ir_timer.setInterval(300)
        self.ir_timer.timeout.connect(lambda: self.player and self.player.mixer.refresh_ir())
        self._show_hardware()

    # ---- construction -----------------------------------------------------------------------
    def _build_source(self) -> QGroupBox:
        box = QGroupBox("1 · Recording")
        grid = QGridLayout(box)
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("Drop a recording on this window, or browse — audio, video or a .cue sheet (.wav .flac .ape .mp3 .mp4 .mkv .cue …)")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        reopen = QPushButton("Open previous result…")
        reopen.setToolTip("Open a folder produced by an earlier run to mix it again without reprocessing")
        reopen.clicked.connect(self._open_job_dialog)
        grid.addWidget(self.path_edit, 0, 0, 1, 6)
        grid.addWidget(browse, 0, 6)
        grid.addWidget(reopen, 0, 7)

        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS))
        self.superres = QCheckBox("AI super-resolution (AudioSR)")
        self.superres.setChecked(True)
        self.sr_steps = QSpinBox()
        self.sr_steps.setRange(5, 200)
        self.sr_steps.setSingleStep(5)
        self.sr_steps.setValue(50)
        self.sr_steps.setPrefix("steps ")
        self.superres.toggled.connect(self.sr_steps.setEnabled)
        self.denoise = QCheckBox("Tape hiss reduction")
        self.denoise.setChecked(True)
        self.denoise_db = QDoubleSpinBox()
        self.denoise_db.setRange(0, 40)
        self.denoise_db.setDecimals(0)
        self.denoise_db.setValue(14)
        self.denoise_db.setPrefix("limit ")
        self.denoise_db.setSuffix(" dB")
        self.denoise.toggled.connect(self.denoise_db.setEnabled)
        self.vocals = QCheckBox("Extract vocals / choir")
        self.start = QPushButton("Remaster")
        self.start.setEnabled(False)
        self.start.setMinimumSize(150, 34)
        self.start.setStyleSheet(
            f"QPushButton:enabled {{ background: {ACCENT}; color: white; font-weight: bold; border-radius: 5px; }}"
        )
        self.start.clicked.connect(self._start)
        grid.addWidget(QLabel("Preset"), 1, 0)
        grid.addWidget(self.preset, 1, 1)
        grid.addWidget(self.superres, 1, 2)
        grid.addWidget(self.sr_steps, 1, 3)
        grid.addWidget(self.denoise, 1, 4)
        grid.addWidget(self.denoise_db, 1, 5)
        grid.addWidget(self.vocals, 1, 6)
        grid.addWidget(self.start, 1, 7)
        grid.setColumnStretch(1, 1)
        self.mix_combo = QComboBox()
        self.mix_combo.setToolTip("Positions, levels and hall saved from an earlier recording. Choosing one also sets the preset "
                                  "and the instruments it was made with.")  # fmt: skip
        self.mix_combo.setAccessibleName("Mix settings")
        self._fill_mix_combo()
        self.mix_combo.currentIndexChanged.connect(self._on_mix_chosen)
        grid.addWidget(QLabel("Mix settings"), 2, 2, 1, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self.mix_combo, 2, 3, 1, 3)
        self.score_path: Path | None = None
        self.score_button = QPushButton("Score (MIDI)…")
        self.score_button.setToolTip("Optional: the score of the piece as a MIDI file, one track per instrument. Its notes are used to "
                                     "divide the string and wind sections among their instruments. Click again to remove it.")  # fmt: skip
        self.score_button.clicked.connect(self._choose_score)
        grid.addWidget(self.score_button, 2, 6, 1, 2)
        self.reference_path: Path | None = None
        self.reference_button = QPushButton("Reference recording…")
        self.reference_button.setToolTip("Optional: a clean recording of the orchestra without the soloist (an accompaniment track). It is "
                                         "aligned, time-warped and re-tuned to this performance and gets its own mixer strip. Click again to remove it.")  # fmt: skip
        self.reference_button.clicked.connect(self._choose_reference)
        grid.addWidget(self.reference_button, 3, 6, 1, 2)
        stems_title = QLabel("Instruments in this recording")
        stems_title.setToolTip("Untick what is not in the recording. Anything unticked that does play ends up in the residual.")
        grid.addWidget(stems_title, 2, 0, 1, 2)
        self.stems_grid = QGridLayout()
        self.stems_grid.setHorizontalSpacing(14)
        self.stem_checks: dict[str, QCheckBox] = {}
        grid.addLayout(self.stems_grid, 3, 0, 1, 6)
        self.preset.currentTextChanged.connect(self._fill_stem_checks)
        self._fill_stem_checks(self.preset.currentText())
        self.effort = QComboBox()
        for key, text in (("fast", "Fast  (about 2/3 of the time)"), ("normal", "Normal"), ("high", "High  (2× the time)"),
                          ("best", "Best  (6× the time)")):  # fmt: skip
            self.effort.addItem(text, key)
        self.effort.setCurrentIndex(1)
        self.effort.setAccessibleName("Separation effort")
        self.effort.setToolTip("How thoroughly the instruments are separated. High analyses every moment in twice as many overlapping "
                               "windows; Best also separates flipped copies of the recording and averages the results. Cleaner stems "
                               "with less bleed and fewer seams, at the cost of time (not memory).")  # fmt: skip
        grid.addWidget(QLabel("Separation effort"), 4, 2, 1, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self.effort, 4, 3, 1, 3)
        self.sr_cutoff, self.sr_ceiling = QSpinBox(), QSpinBox()
        for spin, prefix, special, tip in (
            (self.sr_cutoff, "new highs from ", "new highs from: auto",
             "Where AudioSR's generated highs begin. Auto measures where the recording's own content ends. "
             "Everything below this frequency is always the original recording."),
            (self.sr_ceiling, "up to ", "up to: full range",
             "AudioSR generates nothing above this frequency. Lower it when the new highs sound artificial or hissy."),
        ):  # fmt: skip
            spin.setRange(0, 20000)
            spin.setSingleStep(500)
            spin.setSuffix(" Hz")
            spin.setPrefix(prefix)
            spin.setSpecialValueText(special)
            spin.setToolTip(tip)
            spin.setAccessibleName(special.split(":")[0])
            self.superres.toggled.connect(spin.setEnabled)
        highs = QHBoxLayout()
        highs.addWidget(self.sr_cutoff)
        highs.addWidget(self.sr_ceiling)
        grid.addLayout(highs, 4, 6, 1, 2)
        self.hardware_label = QLabel()
        self.hardware_label.setStyleSheet("color: palette(placeholder-text);")
        grid.addWidget(self.hardware_label, 5, 0, 1, 8)
        return box

    def _choose_reference(self) -> None:
        if self.reference_path is not None:
            self.reference_path = None
            self.reference_button.setText("Reference recording…")
            return
        name, _ = QFileDialog.getOpenFileName(self, "Choose a clean recording of the orchestra part", "", MEDIA_FILTER)
        if name:
            self.reference_path = Path(name)
            self.reference_button.setText(f"Reference: {self.reference_path.name[:24]} ✕")

    def _choose_score(self) -> None:
        if self.score_path is not None:
            self.score_path = None
            self.score_button.setText("Score (MIDI)…")
            return
        name, _ = QFileDialog.getOpenFileName(self, "Choose the score of this piece", "", "MIDI score (*.mid *.midi)")
        if not name:
            return
        try:
            from .stages.score import load_score

            score = load_score(name)
        except ValueError as exc:
            QMessageBox.warning(self, "Score", str(exc))
            return
        self.score_path = Path(name)
        self.score_button.setText(f"Score: {self.score_path.name[:28]} ✕")
        known = sorted({p.stem for p in score.parts if p.stem and len(p.notes)})
        unknown = [p.name for p in score.parts if p.stem is None and len(p.notes)]
        self.status.setText(f"Score loaded: parts for {', '.join(known) or 'no known instrument'}"
                            + (f"; not recognised: {', '.join(unknown)}" if unknown else ""))  # fmt: skip

    def _fill_mix_combo(self, select: str | None = None) -> None:
        self.mix_combo.blockSignals(True)
        self.mix_combo.clear()
        self.mix_combo.addItem("Preset defaults", None)
        for name in list_mixes():
            self.mix_combo.addItem(name, name)
        index = self.mix_combo.findData(select) if select else 0
        self.mix_combo.setCurrentIndex(max(index, 0))
        self.mix_combo.blockSignals(False)

    def _on_mix_chosen(self) -> None:
        """A saved mix was picked for the next run: show the preset and instruments it was made with."""
        name = self.mix_combo.currentData()
        if not name:
            return
        try:
            data = load_mix(name)
        except ValueError as exc:
            QMessageBox.warning(self, "Mix settings", str(exc))
            self.mix_combo.setCurrentIndex(0)
            return
        if data.get("preset") in PRESETS:
            self.preset.setCurrentText(data["preset"])  # rebuilds the instrument checklist
        for stem, check in self.stem_checks.items():
            check.setChecked(stem in data["stems"])

    def _fill_stem_checks(self, preset: str) -> None:
        """One checkbox per stem of the chosen preset, all ticked."""
        while self.stems_grid.count():
            item = self.stems_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.stem_checks = {}
        for index, (name, stem) in enumerate(PRESETS[preset].stems.items()):
            check = QCheckBox(stem.label)
            check.setChecked(True)
            if stem.score_only:
                check.setToolTip("Needs a score with separate first and second violin parts; they then replace the single Violins stem. "
                                 "Without a score the single Violins stem is extracted instead.")  # fmt: skip
            if stem.subtract:
                check.setToolTip("What the family's individual instruments did not claim. Keep it on unless the family is absent. "
                                 "With a score it is always extracted: the score divides this stem among the instruments.")  # fmt: skip
            self.stem_checks[name] = check
            self.stems_grid.addWidget(check, index // 7, index % 7)

    def _build_progress(self) -> QGroupBox:
        box = QGroupBox("2 · Processing")
        layout = QVBoxLayout(box)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.status = QLabel("Idle")
        self.status.setWordWrap(True)
        layout.addWidget(self.bar)
        layout.addWidget(self.status)
        return box

    def _build_mixer(self) -> QGroupBox:
        box = QGroupBox("3 · Listen and mix")
        layout = QVBoxLayout(box)
        top = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.mode_buttons: dict[str, QPushButton] = {}
        for key, text in (("original", "A · Original VHS"), ("master", "B · Remastered"), ("live", "Live mixer")):
            button = QPushButton(text)
            button.setCheckable(True)
            button.setMinimumHeight(30)
            button.setStyleSheet(f"QPushButton:checked {{ background: {ACCENT}; color: white; font-weight: bold; }}")
            button.clicked.connect(lambda _=False, k=key: self._set_mode(k))
            self.mode_group.addButton(button)
            self.mode_buttons[key] = button
            top.addWidget(button)
        self.match = QCheckBox("Match A to B loudness")
        self.match.setChecked(True)
        self.match.setToolTip("Raises the original to the master's level so louder does not simply sound better")
        self.match.toggled.connect(self._on_match)
        top.addSpacing(12)
        top.addWidget(self.match)
        self.stale_label = QLabel("Mixer changed — render to update the master.")
        self.stale_label.setStyleSheet("color: #b36b00;")
        self.stale_label.setVisible(False)
        top.addSpacing(12)
        top.addWidget(self.stale_label)
        top.addStretch(1)
        self.view_buttons: dict[str, QPushButton] = {}
        for key, text, tip in (("stage", "Stage", "Show the stage: where every instrument sits"),
                               ("tracks", "Tracks", "Show the multitrack view: one waveform per instrument")):  # fmt: skip
            button = QPushButton(text)
            button.setCheckable(True)
            button.setChecked(True)
            button.setToolTip(tip)
            button.setStyleSheet("QPushButton:checked { font-weight: bold; }")
            self.view_buttons[key] = button
            top.addWidget(button)
        layout.addLayout(top)

        transport = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.setMinimumSize(80, 32)
        self.play.clicked.connect(self._toggle_play)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.setAccessibleName("Position")
        self.seek.sliderReleased.connect(self._seek_released)
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setMinimumWidth(90)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        transport.addWidget(self.play)
        transport.addWidget(self.seek, 1)
        transport.addWidget(self.time_label)
        layout.addLayout(transport)
        hint = QLabel("A and B play the exact files. The live mixer runs the same processing in real time, without bus "
                      "compression and limiting; Render master writes the files with your settings.")  # fmt: skip
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(placeholder-text);")
        layout.addWidget(hint)

        self.stage = StageView()
        self.stage.moved.connect(self._on_stage_moved)
        self.stage.selected.connect(self._select)
        layout.addWidget(self.stage)
        self.tracks = TracksView()
        self.tracks.seek.connect(lambda fraction: self.player and self.player.seek(int(fraction * self.player.mixer.frames)))
        self.tracks.solo_clicked.connect(lambda name: self.strip_controls[name]["solo"].toggle())
        self.tracks.mute_clicked.connect(lambda name: self.strip_controls[name]["mute"].toggle())
        self.tracks.selected.connect(self._select)
        layout.addWidget(self.tracks)
        self.view_buttons["stage"].toggled.connect(self.stage.setVisible)
        self.view_buttons["tracks"].toggled.connect(self.tracks.setVisible)
        self.strip_controls: dict[str, dict] = {}
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._toggle_play)
        self.strips_layout = QGridLayout()
        self.strips_layout.setSpacing(8)
        layout.addLayout(self.strips_layout)
        self.globals_layout = QHBoxLayout()
        layout.addLayout(self.globals_layout)

        actions = QHBoxLayout()
        self.render_button = QPushButton("Render master")
        self.render_button.setMinimumSize(170, 32)
        self.render_button.setStyleSheet(
            f"QPushButton:enabled {{ background: {ACCENT}; color: white; font-weight: bold; border-radius: 5px; }}"
        )
        self.render_button.clicked.connect(self._render)
        self.mp3_button = QPushButton("Export MP3…")
        self.mp3_button.setToolTip("Save the rendered master as a 320 kbps MP3")
        self.mp3_button.clicked.connect(self._export_mp3)
        self.zip_button = QPushButton("Export all (ZIP)…")
        self.zip_button.clicked.connect(self._export_zip)
        self.folder_button = QPushButton("Open output folder")
        self.folder_button.clicked.connect(lambda: self.player and QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.player.mixer.job_dir))))
        self.save_mix_button = QPushButton("Save mix settings…")
        self.save_mix_button.setToolTip("Save the positions, levels, hall and master settings to reuse on other recordings")
        self.save_mix_button.clicked.connect(self._save_mix)
        self.load_mix_button = QPushButton("Load mix settings…")
        self.load_mix_button.setToolTip("Apply saved settings to this recording (instruments are matched by name)")
        self.load_mix_button.clicked.connect(self._load_mix)
        for widget in (self.render_button, self.mp3_button, self.zip_button, self.folder_button):
            actions.addWidget(widget)
        actions.addStretch(1)
        actions.addWidget(self.save_mix_button)
        actions.addWidget(self.load_mix_button)
        layout.addLayout(actions)
        return box

    def _show_hardware(self) -> None:
        try:
            from . import hardware

            hw = hardware.detect(self.device)
            self.device = hw.device
            text = f"Running on {hw.name}" + (f" ({hw.vram_gb} GB)" if hw.vram_gb else "")
            text += f" · ffmpeg {hw.ffmpeg}" if hw.ffmpeg else " · ffmpeg NOT FOUND (video files and some formats will fail)"
            if hw.notes:
                text += " · " + " ".join(hw.notes)
        except Exception as exc:
            text = f"Hardware check failed: {exc}"
        self.hardware_label.setText(text)

    # ---- choosing input ------------------------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
        if urls:
            path = Path(urls[0].toLocalFile())
            if path.is_dir():
                self.open_job(path)
            else:
                self._choose(path)

    def _browse(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Choose a recording", "", MEDIA_FILTER)
        if name:
            self._choose(Path(name))

    def _choose_cue_track(self, sheet: Path) -> Path | None:
        """Ask which track of a CUE sheet to open and cut it out (losslessly) as an ordinary file."""
        from . import cue

        try:
            tracks = cue.parse(sheet)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "CUE sheet", str(exc))
            return None
        labels = [t.label for t in tracks]
        choice, ok = QInputDialog.getItem(self, sheet.name, f"{len(tracks)} tracks — which one?", labels, 0, False)
        if not ok:
            return None
        track = tracks[labels.index(choice)]
        self.status.setText(f"Reading {track.label} from {track.file.name}…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            return cue.extract(track, self.output_dir / "_cue" / sheet.stem)
        except RuntimeError as exc:
            QMessageBox.critical(self, "CUE sheet", str(exc))
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def _choose(self, path: Path) -> None:
        if path.suffix.lower() == ".cue":
            picked = self._choose_cue_track(path)
            if picked is None:
                return
            path = picked
        if path.suffix.lower() not in audio_io.AUDIO_SUFFIXES | audio_io.VIDEO_SUFFIXES:
            QMessageBox.warning(self, "Unsupported file", f"{path.name} is not a supported audio or video file.")
            return
        self.input_path = path
        self.path_edit.setText(str(path))
        self.start.setEnabled(self.worker is None)

    def _open_job_dialog(self) -> None:
        start = str(self.output_dir) if self.output_dir.is_dir() else ""
        name = QFileDialog.getExistingDirectory(self, "Open a previous result folder", start)
        if name:
            self.open_job(Path(name))

    # ---- processing ------------------------------------------------------------------------------
    def _busy(self, busy: bool) -> None:
        self.start.setEnabled(not busy and self.input_path is not None)
        self.render_button.setEnabled(not busy)
        self.zip_button.setEnabled(not busy)
        self.mp3_button.setEnabled(not busy)

    def _on_progress(self, fraction: float, message: str) -> None:
        self.bar.setValue(int(fraction * 1000))
        self.status.setText(f"{fraction * 100:.0f}% — {message}")

    def _run(self, fn: Callable, on_done: Callable) -> None:
        self.worker = Worker(fn, self)
        self.worker.progress.connect(self._on_progress)
        self.worker.succeeded.connect(on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self._busy(True)
        self.worker.start()

    def _on_worker_finished(self) -> None:
        self.worker = None
        self._busy(False)

    def _on_failed(self, message: str) -> None:
        self.status.setText(f"Failed: {message}")
        QMessageBox.critical(self, "Processing failed", message)

    def _start(self) -> None:
        if self.input_path is None:
            return
        self._close_player()
        chosen = [name for name, check in self.stem_checks.items() if check.isChecked()]
        if not chosen:
            QMessageBox.warning(self, "No instruments", "Tick at least one instrument to extract.")
            return
        cfg = get_preset(self.preset.currentText(), vocals=self.vocals.isChecked())
        try:
            select_stems(cfg, [*chosen, *(["vocals"] if self.vocals.isChecked() else [])], score=self.score_path is not None)
        except ValueError as exc:
            QMessageBox.warning(self, "Instruments", str(exc))
            return
        for name, check in self.stem_checks.items():  # show what will really be extracted
            check.setChecked(name in cfg.stems)
        cfg.score = str(self.score_path) if self.score_path else None
        if self.reference_path:
            use_reference(cfg, self.reference_path)
        if self.mix_combo.currentData():
            try:
                apply_mix(cfg, load_mix(self.mix_combo.currentData()))
            except ValueError as exc:
                QMessageBox.warning(self, "Mix settings", str(exc))
                return
        cfg.superres, cfg.sr_steps = self.superres.isChecked(), self.sr_steps.value()
        cfg.denoise, cfg.denoise_atten_db = self.denoise.isChecked(), self.denoise_db.value()
        cfg.separation_effort = self.effort.currentData() or "normal"
        cfg.sr_cutoff_hz, cfg.sr_ceiling_hz = float(self.sr_cutoff.value()), float(self.sr_ceiling.value())
        if cfg.sr_cutoff_hz and cfg.sr_ceiling_hz and cfg.sr_ceiling_hz <= cfg.sr_cutoff_hz:
            QMessageBox.warning(self, "AudioSR", "The upper limit of the new highs must be above where they begin.")
            return
        source, out, models, device = self.input_path, self.output_dir, self.models_dir, self.device
        self.bar.setValue(0)
        self.status.setText("Starting…")

        def job(progress):
            from .pipeline import run

            return run(source, cfg, out, models, device, progress)

        self._run(job, lambda result: self.open_job(result.job_dir, cfg))

    # ---- opening a prepared job ------------------------------------------------------------------
    def _close_player(self) -> None:
        self.tracks.stop()
        if self.player is not None:
            self.player.close()
            self.player = None
        self.mix_box.setEnabled(False)

    def open_job(self, job_dir: Path, cfg: RemasterConfig | None = None) -> None:
        from .engine import LiveMixer, Player

        job_dir = Path(job_dir)
        if not (job_dir / "work" / "state.json").is_file():
            QMessageBox.warning(self, "Not a result folder", f"{job_dir} does not contain a processed recording (work/state.json).")
            return
        self._close_player()
        if cfg is None:
            try:
                cfg = RemasterConfig.from_dict(json.loads((job_dir / "report.json").read_text("utf-8"))["config"])
            except (OSError, ValueError, KeyError, TypeError):
                cfg = get_preset("orchestra-piano")
        self.cfg = cfg
        try:
            self.player = Player(LiveMixer(job_dir, cfg))
        except Exception as exc:
            QMessageBox.critical(self, "Could not open the result", str(exc))
            return
        self._build_strips()
        self.mix_box.setEnabled(True)
        self._set_stale(False)
        self._set_mode("master" if self.player.mixer.master is not None else "live")
        self.bar.setValue(1000)
        self.status.setText(f"Ready — {job_dir}")
        self._show_report()

    def _clear(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _build_strips(self) -> None:
        self._clear(self.strips_layout)
        self._clear(self.globals_layout)
        cfg, mixer = self.cfg, self.player.mixer
        levels = mixer.state.get("stem_rms_db") or {}
        quiet = {name for name in mixer.dry if levels.get(name, 0.0) < -70.0}
        shown = {name: cfg.stems[name] for name in mixer.dry}
        self.stage.set_stems(shown, quiet)
        for view in (self.stage, self.tracks):
            view.current = None
            view.is_solo = lambda name: name in mixer.live.solo
            view.any_solo = lambda: bool(mixer.live.solo & set(mixer.dry))
        work = mixer.job_dir / "work"
        self.tracks.set_job(shown, quiet, {name: work / "dry" / f"{name}.flac" for name in shown}, work / "peaks", mixer.frames, TARGET_SR)
        self.strip_controls = {}
        columns = 4 if len(shown) <= 7 else 5
        column = 0
        for name, stem in shown.items():
            box, layout, solo, mute = _strip_box(stem.label, icon_for(name, stem)[0], FAMILY_COLORS.get(getattr(stem, "family", "other")))
            mute.setChecked(stem.mute)
            solo.toggled.connect(lambda on, n=name: (mixer.live.solo.add(n) if on else mixer.live.solo.discard(n)))
            solo.toggled.connect(lambda _on: self._refresh_views())
            mute.toggled.connect(lambda on, s=stem: self._edit(lambda: setattr(s, "mute", on)))
            volume = LabeledSlider("Volume", -24, 12, 0.5, stem.gain_db, lambda v: f"{v:+.1f} dB")
            volume.changed.connect(lambda v, s=stem: self._edit(lambda: setattr(s, "gain_db", v)))
            pan = LabeledSlider("Pan", -1, 1, 0.01, stem.pan, _pan_text)
            pan.changed.connect(lambda v, s=stem: self._edit(lambda: setattr(s, "pan", round(v, 2))))
            depth = LabeledSlider("Depth", SEND_FRONT, SEND_BACK, 0.05, stem.hall_send,
                                  lambda v: f"{(v - SEND_FRONT) / (SEND_BACK - SEND_FRONT) * 100:.0f}%")  # fmt: skip
            depth.setToolTip("0% = front of the stage (dry), 100% = back wall (most hall)")
            depth.changed.connect(lambda v, s=stem: self._edit(lambda: setattr(s, "hall_send", round(v, 2))))
            width = LabeledSlider("Width", 0, 1, 0.05, stem.width, lambda v: f"{v * 100:.0f}%")
            width.setToolTip("How much of the stage the instrument occupies: 0% is a point, 100% a whole section. "
                             "Also on the mouse wheel in the stage view.")  # fmt: skip
            width.changed.connect(lambda v, s=stem: self._edit(lambda: setattr(s, "width", round(v, 2))))
            self.strip_controls[name] = {"pan": pan, "depth": depth, "width": width, "solo": solo, "mute": mute, "box": box}
            for widget in (volume, pan, depth, width):
                layout.addWidget(widget)
            if not getattr(stem, "keep_stereo", False) and mixer.mono_source:
                tilt = LabeledSlider("Register", -1, 1, 0.05, getattr(stem, "tilt", 0.0), _register_text)
                tilt.setToolTip("Spreads the instrument's own range across the stage: low notes to one side, high notes to the other. "
                                "Left of centre (low L) is a piano from the player's seat, bass on the left and treble on the right; "
                                "right of centre (low R) is a string section, violins left and basses right. The mono sum is not affected.")  # fmt: skip
                tilt.changed.connect(lambda v, s=stem: self._edit(lambda: setattr(s, "tilt", round(v, 2))))
                layout.addWidget(tilt)
            if stem.enhance is not None and name in mixer.wet:
                enhance = LabeledSlider("AI enhance", 0, 1, 0.01, stem.enhance, lambda v: f"{v * 100:.0f}%")
                enhance.changed.connect(lambda v, s=stem: self._edit(lambda: setattr(s, "enhance", v)))
                layout.addWidget(enhance)
            if name in quiet:
                note = QLabel("Nearly silent in this recording")
                note.setStyleSheet("color: palette(placeholder-text);")
                layout.addWidget(note)
            layout.addStretch(1)
            self.strips_layout.addWidget(box, column // columns, column % columns)
            column += 1

        box, layout, solo, mute = _strip_box("Hall Ambience")
        solo.toggled.connect(lambda on: setattr(mixer.live, "hall_solo", on))
        mute.toggled.connect(lambda on: self._edit(lambda: setattr(mixer.live, "hall_mute", on)))
        wet = LabeledSlider("Wet level", 0, 0.35, 0.01, min(cfg.hall_reverb, 0.35), lambda v: f"{v * 100:.0f}%")
        wet.changed.connect(lambda v: self._edit(lambda: setattr(cfg, "hall_reverb", v)))
        rt60 = LabeledSlider("RT60", 0.8, 4.0, 0.1, cfg.hall_rt60, lambda v: f"{v:.1f} s")
        rt60.changed.connect(lambda v: self._edit(lambda: setattr(cfg, "hall_rt60", round(v, 2)), ir=True))
        er = LabeledSlider("ER width", 0, 1, 0.05, cfg.hall_er_width, lambda v: f"{v * 100:.0f}%")
        er.changed.connect(lambda v: self._edit(lambda: setattr(cfg, "hall_er_width", round(v, 2)), ir=True))
        for widget in (wet, rt60, er):
            layout.addWidget(widget)
        if cfg.hall_ir:
            rt60.setEnabled(False)
            er.setEnabled(False)
            rt60.setToolTip(f"Using the impulse response {cfg.hall_ir}")
        layout.addStretch(1)
        self.strips_layout.addWidget(box, column // columns, column % columns)

        width = LabeledSlider("Stage width", 0, 1, 0.01, cfg.stereo_width, lambda v: f"{v * 100:.0f}%", 90)
        width.changed.connect(lambda v: self._edit(lambda: setattr(cfg, "stereo_width", v)))
        residual = LabeledSlider("Residual", -60, 0, 1, max(cfg.residual_db, -60), lambda v: "off" if v <= -60 else f"{v:.0f} dB", 90)
        residual.setToolTip("Everything the instrument stems did not claim: room ambience, other instruments, audience noise. "
                            "Higher sounds more natural, lower is cleaner. The bass below 180 Hz is always kept.")  # fmt: skip
        residual.changed.connect(lambda v: self._edit(lambda: setattr(cfg, "residual_db", -120.0 if v <= -60 else v)))
        self.globals_layout.addWidget(width, 1)
        self.globals_layout.addSpacing(24)
        self.globals_layout.addWidget(residual, 1)

    def _on_stage_moved(self, name: str) -> None:
        """An instrument was dragged (or its width turned) in the stage view: mirror it in the strip's sliders."""
        stem, controls = self.cfg.stems[name], self.strip_controls.get(name)
        if controls:
            controls["pan"].set_value(stem.pan)
            controls["depth"].set_value(stem.hall_send)
            controls["width"].set_value(stem.width)
        self._set_stale(True)

    def _select(self, name: str) -> None:
        """Highlight one instrument everywhere: its strip, its icon on the stage, its track."""
        for key, controls in self.strip_controls.items():
            controls["box"].setStyleSheet(f"QGroupBox#strip {{ border: 2px solid {ACCENT}; border-radius: 5px; }}" if key == name else "")
        self.stage.current = self.tracks.current = name
        self._refresh_views()

    def _refresh_views(self) -> None:
        self.stage.update()
        self.tracks.refresh()

    def _edit(self, apply: Callable[[], None], ir: bool = False) -> None:
        """Apply a mixer change: the live engine reads the same config object, so it is heard at once."""
        apply()
        if ir:
            self.ir_timer.start()
        self._refresh_views()
        self._set_stale(True)

    def _set_stale(self, stale: bool) -> None:
        self._stale = stale
        self.stale_label.setVisible(stale)

    # ---- transport -------------------------------------------------------------------------------
    def _set_mode(self, mode: str) -> None:
        if self.player is None:
            return
        if mode == "master" and self.player.mixer.master is None:
            mode = "live"
        self.mode_buttons[mode].setChecked(True)
        if self.player.mixer.live.mode != mode:
            self.player.mixer.live.mode = mode
            self.player.flush()

    def _on_match(self, on: bool) -> None:
        if self.player is not None:
            self.player.mixer.live.match_loudness = on
            if self.player.mixer.live.mode == "original":
                self.player.flush()

    def _toggle_play(self) -> None:
        if self.player is None:
            return
        try:
            if self.player.playing:
                self.player.pause()
            else:
                self.player.play()
        except Exception as exc:
            QMessageBox.critical(self, "Audio output", f"Could not start playback: {exc}")

    def _seek_released(self) -> None:
        if self.player is not None:
            self.player.seek(int(self.seek.value() / 1000 * self.player.mixer.frames))

    def _tick(self) -> None:
        player = self.player
        if player is None:
            return
        total = player.mixer.frames
        if player.error:
            message, player.error = player.error, None
            QMessageBox.critical(self, "Playback stopped", message)
        if player.playing is False and self.play.text() == "Pause" and player.finished:
            player.pause()
            player.seek(0)
        self.play.setText("Pause" if player.playing else "Play")
        if not self.seek.isSliderDown():
            self.seek.setValue(int(player.position / max(total, 1) * 1000))
        if self.tracks.isVisible():
            self.tracks.set_position(player.position / max(total, 1))
        shown = self.seek.value() / 1000 * total if self.seek.isSliderDown() else player.position
        self.time_label.setText(f"{fmt_time(shown / TARGET_SR)} / {fmt_time(total / TARGET_SR)}")

    # ---- render / export ---------------------------------------------------------------------------
    def _save_mix(self) -> None:
        if self.cfg is None:
            return
        current = self.mix_combo.currentData() or ""
        name, ok = QInputDialog.getText(self, "Save mix settings", "Name (it will appear under Mix settings for new recordings):", text=current)
        name = name.strip()
        if not ok or not name:
            return
        if name in list_mixes() and QMessageBox.question(
            self, "Replace?", f"Mix settings named '{name}' already exist. Replace them?"
        ) != QMessageBox.StandardButton.Yes:
            return
        cfg = copy.deepcopy(self.cfg)
        if self.player is not None and self.player.mixer.live.hall_mute:
            cfg.hall_reverb = 0.0
        try:
            path = save_mix(cfg, name)
        except OSError as exc:
            QMessageBox.critical(self, "Could not save", str(exc))
            return
        self._fill_mix_combo(select=path.stem)
        self.status.setText(f"Mix settings saved — {path}")

    def _load_mix(self) -> None:
        if self.cfg is None or self.player is None:
            return
        names = list_mixes()
        choices = [*names, "Choose a file…"]
        choice, ok = QInputDialog.getItem(self, "Load mix settings", "Apply to this recording:", choices, 0, False)
        if not ok:
            return
        source: str | None = choice
        if choice == "Choose a file…":
            folder = mixes_dir()
            source, _ = QFileDialog.getOpenFileName(self, "Load mix settings", str(folder if folder.is_dir() else Path.home()), "Mix settings (*.json)")
            if not source:
                return
        try:
            data = load_mix(source)
            untouched = apply_mix(self.cfg, data)
        except ValueError as exc:
            QMessageBox.warning(self, "Mix settings", str(exc))
            return
        self.player.mixer.refresh_ir()
        self._build_strips()  # sliders and stage view now show the loaded values
        self._set_stale(True)
        present = set(self.player.mixer.dry)
        missing = [self.cfg.stems[n].label for n in untouched if n in present]
        applied = len([n for n in data["stems"] if n in present])
        note = f" {', '.join(missing)} kept their current settings (not in the saved mix)." if missing else ""
        self.status.setText(f"Loaded mix settings for {applied} instruments.{note} Render master to apply them to the files.")

    def _render(self) -> None:
        if self.player is None or self.worker is not None:
            return
        mixer = self.player.mixer
        cfg = copy.deepcopy(self.cfg)
        if mixer.live.hall_mute:
            cfg.hall_reverb = 0.0
        job_dir, name = mixer.job_dir, mixer.name

        def job(progress):
            from .pipeline import remix

            return remix(job_dir, cfg, name, progress)

        def done(result) -> None:
            self.player.swap_master()
            self._set_stale(False)
            self._set_mode("master")
            self.status.setText(f"Rendered in {result.seconds:.1f} s — {result.master_wav}")
            self._show_report()

        self.status.setText("Rendering master…")
        self._run(job, done)

    def _export_mp3(self) -> None:
        if self.player is None or self.worker is not None:
            return
        mixer = self.player.mixer
        master = mixer.job_dir / f"{mixer.name}_remaster.wav"
        if not master.is_file():
            QMessageBox.information(self, "Nothing to export", "Render the master first.")
            return
        if self._stale and QMessageBox.question(
            self, "Mixer changed", "The mixer has changed since the last render. Export the last rendered master anyway?"
        ) != QMessageBox.StandardButton.Yes:
            return
        target, _ = QFileDialog.getSaveFileName(self, "Export MP3", str(mixer.job_dir.parent / f"{mixer.name}_remaster.mp3"), "MP3 (*.mp3)")
        if not target:
            return
        name = mixer.name

        def job(progress):
            progress(0.5, "Encoding MP3 (320 kbps)")
            return audio_io.export_mp3(master, target, 320, title=name)

        self._run(job, lambda path: self.status.setText(f"Exported {path}"))

    def _export_zip(self) -> None:
        if self.player is None or self.worker is not None:
            return
        mixer = self.player.mixer
        files = [mixer.job_dir / f"{mixer.name}_remaster.wav", mixer.job_dir / f"{mixer.name}_remaster.flac",
                 mixer.job_dir / f"{mixer.name}_remaster.mp3", mixer.job_dir / "report.json"]  # fmt: skip
        files += sorted((mixer.job_dir / "stems").glob("*.wav"))
        files = [f for f in files if f.is_file()]
        if len(files) < 2:
            QMessageBox.information(self, "Nothing to export", "Render the master first.")
            return
        if self._stale and QMessageBox.question(
            self, "Mixer changed", "The mixer has changed since the last render. Export the last rendered master anyway?"
        ) != QMessageBox.StandardButton.Yes:
            return
        target, _ = QFileDialog.getSaveFileName(self, "Export ZIP", str(mixer.job_dir.parent / f"{mixer.name}_remaster.zip"), "ZIP archive (*.zip)")
        if not target:
            return
        job_dir = mixer.job_dir
        total = sum(f.stat().st_size for f in files) or 1

        def job(progress):
            done = 0
            with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
                for path in files:
                    arcname = path.name if path.parent == job_dir else f"stems/{path.name}"
                    with archive.open(arcname, "w", force_zip64=True) as dest, open(path, "rb") as src:
                        while chunk := src.read(1 << 20):
                            dest.write(chunk)
                            done += len(chunk)
                            progress(done / total, f"Writing {path.name}")
            return target

        self._run(job, lambda path: self.status.setText(f"Exported {path}"))

    # ---- report ----------------------------------------------------------------------------------
    def _show_report(self) -> None:
        r = self.player.mixer.report if self.player else {}
        rows: list[tuple[str, str]] = []
        if (src := r.get("source")) and "sample_rate" in src:
            rows.append(("Source", f"{src['file']} — {src['sample_rate']} Hz, {src['channels']} ch, {fmt_time(src['duration'])}"
                         + (" (audio extracted from video)" if src.get("from_video") else "")))  # fmt: skip
        if "mono_source" in r:
            rows.append(("Stereo image", (f"Mono / dual-mono (L/R correlation {r.get('stereo_correlation', '?')}) — stage rebuilt by the upmixer"
                                          if r["mono_source"] else f"Stereo (L/R correlation {r.get('stereo_correlation', '?')}) — original image kept")))  # fmt: skip
        if r.get("declipped_runs"):
            rows.append(("Clipping", f"{r['declipped_runs']} clipped peaks rebuilt"))
        if hum := r.get("hum"):
            rows.append(("Mains hum", f"{hum['fundamental']} Hz — notched " + ", ".join(f"{f:g}" for f in hum["notched"]) + " Hz"
                         if hum["notched"] else "None detected"))  # fmt: skip
        if rf := r.get("reference"):
            rows.append((f"Reference ({rf['file']})", f"Match {rf['confidence']}, performance lasts {rf['tempo_ratio']}× the reference, "
                         f"re-tuned {rf['retuned_cents']:+.0f} cents, used in {rf['used_share']:.0%} of its playing time"))  # fmt: skip
        if sc := r.get("score"):
            if sc.get("used"):
                text = "; ".join(f"{k} divided into {', '.join(v)}" for k, v in sc["split"].items())
                text += f" — match {sc['confidence']}, performance lasts {sc['tempo_ratio']}× the score"
            else:
                text = f"Not used (match {sc['confidence']})"
            if sc.get("unrecognised_parts"):
                text += f"; parts not recognised: {', '.join(sc['unrecognised_parts'])}"
            rows.append((f"Score ({sc['file']})", text))
        tone = r.get("tone") or {}
        if tone.get("applied"):
            rows.append(("Tonal restoration", f"Rebalanced towards an orchestral reference: up to +{tone['max_boost_db']} dB, "
                         f"-{tone['max_cut_db']} dB (" + ", ".join(f"{f} Hz {g:+.0f}" for f, g in tone["curve"].items()) + ")"))  # fmt: skip
        dn = r.get("denoise") or {}
        if dn.get("reason"):
            rows.append(("Hiss reduction", f"Not applied — {dn['reason']}"))
        if dn.get("engine", "off") != "off":
            loss = dn.get("deepfilternet_programme_loss_db")
            if dn["engine"] == "spectral":
                text = f"Spectral, limit {dn['limit_db']:g} dB"
                if loss is not None:
                    text += f" — DeepFilterNet 3 was bypassed because it would remove {-loss:.0f} dB of the music itself"
            else:
                text = f"DeepFilterNet 3, limit {dn['limit_db']:g} dB"
            rows.append(("Hiss reduction", text))
        if r.get("warnings"):
            rows.append(("Warnings", " ".join(r["warnings"])))
        if r.get("superres_before"):
            rows.append(("AudioSR", f"Recording reaches {r['bandwidth_hz'] / 1000:.1f} kHz; extended above that before separation "
                         "(no per-stem amount: the stems are already full-band)"))  # fmt: skip
        elif r.get("superres_skipped"):
            rows.append(("AudioSR", f"Skipped — the recording already reaches {r['bandwidth_hz'] / 1000:.1f} kHz, so there is nothing to restore"))
        elif r.get("bandwidth_hz") and r.get("cutoff_hz"):
            rows.append(("AudioSR", f"Recording reaches {r['bandwidth_hz'] / 1000:.1f} kHz; regenerated above "
                         + ", ".join(f"{k} {v / 1000:.1f} kHz" for k, v in r["cutoff_hz"].items())))  # fmt: skip
        if r.get("stem_rms_db"):
            rows.append(("Stem levels (RMS)", " · ".join(f"{k} {v} dB" for k, v in r["stem_rms_db"].items())))
        if m := r.get("master"):
            rows.append(("Master", f"Peak {m['peak_db']} dBFS · make-up {m['gain_db']} dB · mono fold-down "
                         f"{r.get('stereo', {}).get('mono_fold_down_db', '?')} dB · L/R correlation {r.get('stereo', {}).get('correlation', '?')}"))  # fmt: skip
        if not rows:
            self.report_label.setText("No master has been rendered for this recording yet.")
            return
        cells = "".join(f"<tr><td style='padding:2px 14px 2px 0; color:gray; white-space:nowrap'>{k}</td><td>{v}</td></tr>" for k, v in rows)
        self.report_label.setText(f"<table>{cells}</table>")

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            answer = QMessageBox.question(self, "Still processing", "Processing is still running. Quit and abandon it?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._close_player()
            os._exit(0)  # the model thread cannot be interrupted cleanly
        self._close_player()
        event.accept()


def run_gui(models_dir: Path, output_dir: Path, device: str = "auto", open_job: Path | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("VHS Concert Remaster")
    app.setStyle("Fusion")
    window = MainWindow(models_dir, output_dir, device)
    window.show()
    if open_job:
        window.open_job(open_job)
    return app.exec()
