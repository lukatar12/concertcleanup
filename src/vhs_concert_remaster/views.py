"""The two pictures of the mix in the desktop app: the stage seen from above, and the multitrack view.

``StageView`` is a spatial mixer: every instrument is an icon on a wooden stage, left/right is its
pan position, front/back its depth (hall send), and the patch of light under it its width.
``TracksView`` is the arrangement view of an audio editor: one coloured waveform per stem on a shared
time ruler, with solo/mute in the track header, a playhead, and click-to-seek.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QRadialGradient
from PySide6.QtWidgets import QSizePolicy, QWidget

FAMILY_COLORS = {"reference": "#d9d9d9", "guitar": "#c0563f", "bass": "#7b5a3a", "voice": "#d77fb0", "strings": "#c9853c",
                 "woodwind": "#5d9c59", "brass": "#d1b23a", "percussion": "#9a7fd1", "keys": "#4b8fc9", "other": "#8c8c8c"}  # fmt: skip
SEND_FRONT, SEND_BACK = 0.6, 1.9  # hall send at the front edge and at the back wall of the stage view
ACCENT = "#a8472c"

# ---- instrument icons -------------------------------------------------------------------------
# Colour emoji from the system font: (keyword in the stem's name or sources, glyphs to try in order, size).
# Instruments that share a glyph are told apart by size, as on a real stage: a double bass is a big violin.
_ICONS: tuple[tuple[str, tuple[str, ...], float], ...] = (
    ("reference", ("\U0001f4bf",), 1.0),
    ("vocal", ("\U0001f3a4",), 0.95),
    ("piano", ("\U0001f3b9",), 1.25),
    ("organ", ("\U0001f3b9",), 1.25),
    ("harp", ("\U0001fa89", "\U0001f3bc"), 1.1),
    ("double-bass", ("\U0001f3bb",), 1.4),
    ("basses", ("\U0001f3bb",), 1.4),
    ("cello", ("\U0001f3bb",), 1.2),
    ("viola", ("\U0001f3bb",), 1.0),
    ("violin", ("\U0001f3bb",), 0.88),
    ("strings", ("\U0001f3bb",), 1.1),
    ("saxophone", ("\U0001f3b7",), 1.05),
    ("bassoon", ("\U0001fa88", "\U0001f3b7"), 1.15),
    ("flute", ("\U0001fa88", "\U0001f3b6"), 0.9),
    ("oboe", ("\U0001fa88", "\U0001f3b7"), 0.95),
    ("clarinet", ("\U0001fa88", "\U0001f3b7"), 1.0),
    ("horn", ("\U0001f4ef",), 1.0),
    ("tuba", ("\U0001f3ba",), 1.3),
    ("trombone", ("\U0001f3ba",), 1.1),
    ("trumpet", ("\U0001f3ba",), 0.9),
    ("brass", ("\U0001f3ba",), 1.1),
    ("wind", ("\U0001fa88", "\U0001f3b7"), 1.05),
    ("timpani", ("\U0001f941",), 1.2),
    ("drums", ("\U0001f941",), 1.2),
    ("percussion", ("\U0001fa98", "\U0001f941"), 1.0),
    ("vibes", ("\U0001f514", "\U0001f3b6"), 0.95),
    ("guitar", ("\U0001f3b8",), 1.1),
)
_FALLBACK_ICON = "\U0001f3b5"
_EMOJI_FAMILIES = ("Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji")
_icon_cache: dict[str, tuple[str, float]] = {}
_emoji_font: QFont | None = None


def emoji_font(pixels: float) -> QFont:
    global _emoji_font
    if _emoji_font is None:
        _emoji_font = QFont()
        _emoji_font.setFamilies(list(_EMOJI_FAMILIES))
    font = QFont(_emoji_font)
    font.setPixelSize(max(int(round(pixels)), 6))
    return font


def icon_for(name: str, stem) -> tuple[str, float]:
    """``(glyph, relative size)`` for a stem, chosen from its name and the model stems it is made of."""
    key = name + "|" + "|".join(getattr(stem, "sources", ()) or ())
    if key not in _icon_cache:
        metrics = QFontMetrics(emoji_font(24))
        found = (_FALLBACK_ICON, 1.0)
        # the stem's own name decides first ("winds" is a flute even though the section contains brass)
        for words in (name.lower(), " ".join(getattr(stem, "sources", ()) or ()).lower()):
            match = next(((glyphs, size) for keyword, glyphs, size in _ICONS if keyword in words), None)
            if match:
                usable = [g for g in match[0] if metrics.inFontUcs4(ord(g))]
                found = (usable[0] if usable else match[0][-1], match[1])
                break
        _icon_cache[key] = found
    return _icon_cache[key]


def _family_color(stem) -> QColor:
    return QColor(FAMILY_COLORS.get(getattr(stem, "family", "other"), FAMILY_COLORS["other"]))


def _short(label: str) -> str:
    return label.replace(" (section)", "")


# ---- stage ------------------------------------------------------------------------------------


class StageView(QWidget):
    """The stage seen from above, audience at the bottom. Drag an instrument: left/right is the pan
    position, front/back is the depth (how much of it goes to the hall). The mouse wheel over an
    instrument changes its width, shown as the patch of light it stands on."""

    moved = Signal(str)  # pan, depth or width of this stem changed
    selected = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setToolTip("Drag an instrument: left/right = pan, towards the back = more hall. Mouse wheel over it = width.")
        self.setAccessibleName("Stage view")
        self.stems: dict = {}
        self.quiet: set[str] = set()
        self.current: str | None = None
        self.is_solo: Callable[[str], bool] = lambda name: False
        self.any_solo: Callable[[], bool] = lambda: False
        self._drag: str | None = None
        self._hover: str | None = None

    def set_stems(self, stems: dict, quiet: set[str]) -> None:
        self.stems, self.quiet = stems, quiet
        self.update()

    # geometry ------------------------------------------------------------------------------
    def _area(self) -> QRectF:
        return QRectF(64, 46, max(self.width() - 128, 10), max(self.height() - 132, 10))

    def _point(self, stem) -> QPointF:
        area = self._area()
        depth = (min(max(stem.hall_send, SEND_FRONT), SEND_BACK) - SEND_FRONT) / (SEND_BACK - SEND_FRONT)
        return QPointF(area.left() + (stem.pan + 1) / 2 * area.width(), area.bottom() - depth * area.height())

    def _nearest(self, pos) -> str | None:
        best, best_d = None, 24.0**2
        for name, stem in self.stems.items():
            point = self._point(stem)
            d = (point.x() - pos.x()) ** 2 + (point.y() - pos.y()) ** 2
            if d < best_d:
                best, best_d = name, d
        return best

    # painting ------------------------------------------------------------------------------
    def _paint_room(self, painter: QPainter) -> None:
        w, h = float(self.width()), float(self.height())
        area = self._area()
        hall = QLinearGradient(0, 0, 0, h)
        hall.setColorAt(0.0, QColor("#221813"))
        hall.setColorAt(1.0, QColor("#0e0b0a"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(hall)
        painter.drawRoundedRect(QRectF(0, 0, w, h), 8, 8)

        # the floor: straight back wall, side walls opening slightly towards the audience, curved apron
        left, right, top, bottom = area.left() - 38, area.right() + 38, area.top() - 22, area.bottom() + 22
        floor = QPainterPath()
        floor.moveTo(left + 16, top)
        floor.lineTo(right - 16, top)
        floor.lineTo(right, bottom)
        floor.quadTo(QPointF(w / 2, bottom + 46), QPointF(left, bottom))
        floor.closeSubpath()
        # acoustic shell behind the players
        shell = QPainterPath()
        shell.moveTo(left + 6, top - 16)
        shell.lineTo(right - 6, top - 16)
        shell.lineTo(right - 16, top)
        shell.lineTo(left + 16, top)
        shell.closeSubpath()
        wall = QLinearGradient(0, top - 16, 0, top)
        wall.setColorAt(0.0, QColor("#3b2a1f"))
        wall.setColorAt(1.0, QColor("#5a4030"))
        painter.setBrush(wall)
        painter.drawPath(shell)
        painter.setPen(QPen(QColor(0, 0, 0, 70), 1))
        panels = 14
        for i in range(1, panels):
            x = left + 16 + (right - left - 32) * i / panels
            painter.drawLine(QPointF(x - (x - w / 2) * 0.03, top - 16), QPointF(x, top))

        wood = QLinearGradient(0, top, 0, bottom + 30)
        wood.setColorAt(0.0, QColor("#8a6238"))
        wood.setColorAt(0.55, QColor("#b08450"))
        wood.setColorAt(1.0, QColor("#c59a62"))
        painter.setPen(QPen(QColor("#4a3220"), 2))
        painter.setBrush(wood)
        painter.drawPath(floor)
        painter.save()
        painter.setClipPath(floor)
        painter.setPen(QPen(QColor(60, 36, 16, 46), 1))
        y, step, row = top, 11.0, 0
        while y < bottom + 46:  # floorboards, with staggered joints
            painter.drawLine(QPointF(left, y), QPointF(right, y))
            x = left + (37 if row % 2 else 97)
            while x < right:
                painter.drawLine(QPointF(x, y), QPointF(x, y + step))
                x += 131
            y += step
            row += 1
        # risers: the rows of an orchestra, arcs around the front centre
        centre = QPointF(area.center().x(), area.bottom() + 8)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for k in (0.34, 0.67, 1.0) if len(self.stems) >= 8 else ():  # an orchestra sits in rows; a small band does not
            rx, ry = area.width() / 2 * (0.25 + 0.75 * k), (area.height() + 8) * k
            rect = QRectF(centre.x() - rx, centre.y() - ry, 2 * rx, 2 * ry)
            painter.setPen(QPen(QColor(40, 22, 8, 70), 3))
            painter.drawArc(rect, 0, 180 * 16)
            painter.setPen(QPen(QColor(255, 236, 200, 60), 1))
            painter.drawArc(rect.translated(0, 2), 0, 180 * 16)
        # stage lighting: bright in the middle, falling off towards the walls
        light = QRadialGradient(QPointF(w / 2, area.center().y() + 20), max(area.width() * 0.62, 10))
        light.setColorAt(0.0, QColor(255, 244, 214, 58))
        light.setColorAt(0.6, QColor(255, 244, 214, 12))
        light.setColorAt(1.0, QColor(0, 0, 0, 70))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(light)
        painter.drawRect(QRectF(left, top, right - left, bottom + 46 - top))
        painter.setPen(QPen(QColor(255, 255, 255, 34), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(area.center().x(), top + 4), QPointF(area.center().x(), bottom + 14))
        painter.restore()

        # the audience: rows of heads in the dark
        painter.setPen(Qt.PenStyle.NoPen)
        for row, y in enumerate((h - 30, h - 15)):
            painter.setBrush(QColor(58, 46, 40, 255 - row * 60))
            x = 22.0 + (9 if row else 0)
            while x < w - 14:
                painter.drawEllipse(QPointF(x, y), 5.0, 5.0)
                painter.drawRoundedRect(QRectF(x - 7, y + 4, 14, 9), 4, 4)
                x += 19
        small = QFont(self.font())
        small.setPointSizeF(max(small.pointSizeF() - 1.0, 6.5))
        painter.setFont(small)
        painter.setPen(QColor(255, 255, 255, 120))
        painter.drawText(QRectF(8, area.center().y() - 9, 40, 18), Qt.AlignmentFlag.AlignLeft, "left")
        painter.drawText(QRectF(w - 48, area.center().y() - 9, 40, 18), Qt.AlignmentFlag.AlignRight, "right")
        painter.drawText(QRectF(0, 4, w, 18), Qt.AlignmentFlag.AlignCenter, "back of the stage  ·  more hall")

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self._paint_room(painter)
        label_font = QFont(self.font())
        label_font.setPointSizeF(max(label_font.pointSizeF() - 0.5, 7.0))
        soloing = self.any_solo()
        # back to front, so nearer instruments overlap farther ones
        for name, stem in sorted(self.stems.items(), key=lambda item: -item[1].hall_send):
            point = self._point(stem)
            color = _family_color(stem)
            dim = stem.mute or name in self.quiet or (soloing and not self.is_solo(name))
            active = name in (self._drag, self._hover) or name == self.current
            glyph, scale = icon_for(name, stem)
            size = 34.0 * scale
            painter.setOpacity(0.38 if dim else 1.0)
            # the patch of floor the instrument occupies: wider = more spread
            spread = 20.0 + 46.0 * min(max(stem.width, 0.0), 1.0)
            patch = QRadialGradient(QPointF(0, 0), 1.0)
            glow = QColor(color)
            glow.setAlpha(170)
            edge = QColor(color)
            edge.setAlpha(0)
            patch.setColorAt(0.0, glow)
            patch.setColorAt(0.55, QColor(color.red(), color.green(), color.blue(), 90))
            patch.setColorAt(1.0, edge)
            painter.save()
            painter.translate(point.x(), point.y() + size * 0.34)
            painter.scale(spread, 13.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(patch)
            painter.drawEllipse(QPointF(0, 0), 1.0, 1.0)
            painter.restore()
            if active:
                painter.setPen(QPen(QColor(255, 255, 255, 230), 1.6))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(point.x(), point.y() + size * 0.34), spread * 0.8, 10.5)
            painter.setFont(emoji_font(size))
            painter.setPen(QColor(255, 255, 255))
            box = QRectF(point.x() - size, point.y() - size * 0.8, size * 2, size * 1.6)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, glyph)
            painter.setFont(label_font)
            text = _short(stem.label)
            label = QRectF(point.x() - 80, point.y() + size * 0.56, 160, 16)
            painter.setPen(QColor(20, 10, 4, 210))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1)):
                painter.drawText(label.translated(dx, dy), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, text)
            painter.setPen(QColor(255, 250, 240))
            painter.drawText(label, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, text)
        painter.setOpacity(1.0)
        painter.end()

    # mouse ---------------------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        self._drag = self._nearest(event.position())
        if self._drag:
            self.current = self._drag
            self.selected.emit(self._drag)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None:
            hover = self._nearest(event.position())
            if hover != self._hover:
                self._hover = hover
                self.setCursor(Qt.CursorShape.OpenHandCursor if hover else Qt.CursorShape.ArrowCursor)
                self.update()
            return
        area, stem = self._area(), self.stems[self._drag]
        pan = (event.position().x() - area.left()) / area.width() * 2 - 1
        depth = (area.bottom() - event.position().y()) / area.height()
        stem.pan = round(float(min(max(pan, -1.0), 1.0)), 2)
        stem.hall_send = round(SEND_FRONT + float(min(max(depth, 0.0), 1.0)) * (SEND_BACK - SEND_FRONT), 2)
        self.moved.emit(self._drag)
        self.update()

    def mouseReleaseEvent(self, _event) -> None:
        self._drag = None
        self.update()

    def wheelEvent(self, event) -> None:
        name = self._nearest(event.position())
        if name is None or event.angleDelta().y() == 0:
            event.ignore()  # not over an instrument: let the window scroll
            return
        stem = self.stems[name]
        stem.width = round(float(min(max(stem.width + (0.05 if event.angleDelta().y() > 0 else -0.05), 0.0), 1.0)), 2)
        self.moved.emit(name)
        self.update()
        event.accept()


# ---- waveform peaks ---------------------------------------------------------------------------

PEAK_BUCKETS = 2000


def compute_peaks(path: str | Path, buckets: int = PEAK_BUCKETS, cancelled: Callable[[], bool] | None = None) -> np.ndarray | None:
    """``(buckets, 2)`` lowest and highest sample of each slice of an audio file (mono fold-down)."""
    import soundfile as sf

    out = np.zeros((buckets, 2), dtype=np.float32)
    with sf.SoundFile(str(path)) as f:
        size = max(1, -(-f.frames // buckets))
        per_read = max(1, 262144 // size)
        i = 0
        while i < buckets:
            if cancelled and cancelled():
                return None
            data = f.read(size * per_read, dtype="float32", always_2d=True)
            if not len(data):
                break
            mono = data.mean(axis=1)
            k = -(-len(mono) // size)
            mono = np.pad(mono, (0, k * size - len(mono))).reshape(k, size)
            k = min(k, buckets - i)
            out[i : i + k, 0], out[i : i + k, 1] = mono.min(axis=1)[:k], mono.max(axis=1)[:k]
            i += k
    return out


def load_peaks(path: Path, cache: Path, buckets: int = PEAK_BUCKETS, cancelled: Callable[[], bool] | None = None) -> np.ndarray | None:
    """Peaks of ``path``, kept in ``cache`` for as long as the audio file does not change."""
    try:
        if cache.is_file() and cache.stat().st_mtime >= path.stat().st_mtime:
            peaks = np.load(cache)
            if peaks.shape == (buckets, 2):
                return peaks
    except (OSError, ValueError):
        pass
    peaks = compute_peaks(path, buckets, cancelled)
    if peaks is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, peaks)
        except OSError:
            pass
    return peaks


class PeakLoader(QThread):
    """Reads the waveform of every track off the GUI thread, one at a time."""

    loaded = Signal(str, object)

    def __init__(self, files: dict[str, Path], cache_dir: Path, parent=None):
        super().__init__(parent)
        self._files, self._cache_dir, self._cancel = dict(files), Path(cache_dir), False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        for name, path in self._files.items():
            if self._cancel:
                return
            try:
                peaks = load_peaks(Path(path), self._cache_dir / f"{name}.npy", cancelled=lambda: self._cancel)
            except Exception:  # an unreadable file only leaves its row empty
                continue
            if peaks is not None and not self._cancel:
                self.loaded.emit(name, peaks)


# ---- multitrack view --------------------------------------------------------------------------


def _ruler_step(seconds_per_pixel: float, min_px: float = 80.0) -> float:
    for step in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600):
        if step / max(seconds_per_pixel, 1e-9) >= min_px:
            return float(step)
    return 3600.0


class TracksView(QWidget):
    """One waveform per stem on a shared time ruler. Click or drag in the waveforms to move the
    playhead; S and M in the track header solo and mute; clicking a header selects the track."""

    seek = Signal(float)  # 0..1
    solo_clicked = Signal(str)
    mute_clicked = Signal(str)
    selected = Signal(str)

    HEADER, RULER, ROW = 196, 24, 40

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setAccessibleName("Tracks")
        self.setToolTip("Click or drag in the waveforms to move the playhead")
        self.stems: dict = {}
        self.quiet: set[str] = set()
        self.peaks: dict[str, np.ndarray] = {}
        self.frames, self.sr = 1, 48000
        self.position = 0.0
        self.current: str | None = None
        self.is_solo: Callable[[str], bool] = lambda name: False
        self.any_solo: Callable[[], bool] = lambda: False
        self._cache: QPixmap | None = None
        self._loader: PeakLoader | None = None
        self._scrubbing = False
        self.setFixedHeight(self.RULER + self.ROW)

    # data ----------------------------------------------------------------------------------
    def set_job(self, stems: dict, quiet: set[str], files: dict[str, Path], cache_dir: Path, frames: int, sr: int) -> None:
        self.stop()
        self.stems, self.quiet, self.frames, self.sr = stems, quiet, max(int(frames), 1), sr
        self.peaks, self.position = {}, 0.0
        self.setFixedHeight(self.RULER + self.ROW * max(len(stems), 1) + 2)
        self._loader = PeakLoader(files, cache_dir, self)
        self._loader.loaded.connect(self._on_peaks)
        self._loader.start()
        self.refresh()

    def stop(self) -> None:
        if self._loader is not None:
            self._loader.cancel()
            self._loader.wait(5000)
            self._loader = None

    def _on_peaks(self, name: str, peaks) -> None:
        if name in self.stems:
            self.peaks[name] = peaks
            self.refresh()

    def refresh(self) -> None:
        """Something that changes the picture of the tracks changed (level, mute, solo, peaks)."""
        self._cache = None
        self.update()

    def set_position(self, fraction: float) -> None:
        fraction = float(min(max(fraction, 0.0), 1.0))
        if abs(fraction - self.position) * max(self.width() - self.HEADER, 1) >= 0.5:
            self.position = fraction
            self.update()

    # geometry ------------------------------------------------------------------------------
    def _wave_rect(self) -> QRectF:
        return QRectF(self.HEADER, self.RULER, max(self.width() - self.HEADER - 1, 10), self.ROW * len(self.stems))

    def _row_at(self, y: float) -> str | None:
        index = int((y - self.RULER) // self.ROW)
        names = list(self.stems)
        return names[index] if y >= self.RULER and 0 <= index < len(names) else None

    def _buttons(self, row: int) -> tuple[QRectF, QRectF]:
        y = self.RULER + row * self.ROW + (self.ROW - 20) / 2
        return QRectF(self.HEADER - 54, y, 22, 20), QRectF(self.HEADER - 28, y, 22, 20)

    # painting ------------------------------------------------------------------------------
    def _render(self) -> QPixmap:
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap(int(self.width() * ratio), int(self.height() * ratio))
        pixmap.setDevicePixelRatio(ratio)
        palette = self.palette()
        text, base, window = palette.windowText().color(), palette.base().color(), palette.window().color()
        dark = base.lightness() < 128
        pixmap.fill(base)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        wave = self._wave_rect()
        faint = QColor(text)
        faint.setAlpha(34)
        small = QFont(self.font())
        small.setPointSizeF(max(small.pointSizeF() - 1.0, 6.5))

        # time ruler
        painter.fillRect(QRectF(0, 0, self.width(), self.RULER), window)
        seconds = self.frames / self.sr
        step = _ruler_step(seconds / wave.width())
        painter.setFont(small)
        t = 0.0
        while t <= seconds:
            x = wave.left() + t / seconds * wave.width()
            painter.setPen(QPen(faint, 1))
            painter.drawLine(QPointF(x, self.RULER - 7), QPointF(x, self.height()))
            label_color = QColor(text)
            label_color.setAlpha(170)
            painter.setPen(label_color)
            stamp = f"{int(t) // 60}:{int(t) % 60:02d}" if step >= 1 else f"{int(t) // 60}:{t % 60:04.1f}"
            painter.drawText(QRectF(x + 4, 2, 70, self.RULER - 4), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, stamp)
            t += step

        # one scale for all tracks, so a quiet instrument looks quiet; compressed so it is still visible
        top = max((float(np.abs(p).max()) for p in self.peaks.values()), default=0.0) or 1.0
        soloing = self.any_solo()
        columns = int(wave.width())
        size = max(1, -(-self.frames // PEAK_BUCKETS))
        starts = np.clip((np.arange(columns) * (self.frames / columns) / size).astype(np.int64), 0, PEAK_BUCKETS - 1)
        xs = wave.left() + np.arange(columns) + 0.5
        for row, (name, stem) in enumerate(self.stems.items()):
            y = self.RULER + row * self.ROW
            color = _family_color(stem)
            dim = stem.mute or name in self.quiet or (soloing and not self.is_solo(name))
            lane = QColor(color)
            lane.setAlpha(26 if not dim else 10)
            painter.fillRect(QRectF(wave.left(), y, wave.width(), self.ROW - 1), lane)
            head = QColor(window)
            if name == self.current:
                head = head.lighter(125) if dark else head.darker(108)
            painter.fillRect(QRectF(0, y, self.HEADER, self.ROW - 1), head)
            painter.fillRect(QRectF(0, y, 5, self.ROW - 1), color)
            painter.setPen(QPen(faint, 1))
            painter.drawLine(QPointF(0, y + self.ROW - 1), QPointF(self.width(), y + self.ROW - 1))
            # header: icon, name, solo and mute
            glyph, _ = icon_for(name, stem)
            painter.setOpacity(0.45 if dim else 1.0)
            painter.setFont(emoji_font(19))
            painter.setPen(text)
            painter.drawText(QRectF(10, y, 28, self.ROW - 1), Qt.AlignmentFlag.AlignCenter, glyph)
            name_font = QFont(self.font())
            name_font.setBold(name == self.current)
            painter.setFont(name_font)
            label = QFontMetrics(name_font).elidedText(_short(stem.label), Qt.TextElideMode.ElideRight, self.HEADER - 104)
            painter.drawText(QRectF(42, y, self.HEADER - 100, self.ROW - 1), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
            painter.setOpacity(1.0)
            for rect, letter, on, lit in zip(self._buttons(row), "SM", (self.is_solo(name), stem.mute), ("#b8860b", "#b3261e")):
                painter.setPen(QPen(faint.darker(100), 1))
                painter.setBrush(QColor(lit) if on else QColor(base))
                painter.drawRoundedRect(rect, 4, 4)
                pen = QColor("white") if on else QColor(text)
                pen.setAlpha(255 if on else 150)
                painter.setPen(pen)
                painter.setFont(small)
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, letter)
            # waveform
            peaks = self.peaks.get(name)
            mid, half = y + (self.ROW - 1) / 2, (self.ROW - 5) / 2
            if peaks is None:
                painter.setPen(faint)
                painter.setFont(small)
                painter.drawText(QRectF(wave.left() + 8, y, 200, self.ROW - 1), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "reading…")
                continue
            gain = 10 ** (float(stem.gain_db) / 20)
            low = np.minimum.reduceat(peaks[:, 0], starts) * gain / top
            high = np.maximum.reduceat(peaks[:, 1], starts) * gain / top
            low, high = -np.clip(-low, 0, 1) ** 0.6, np.clip(high, 0, 1) ** 0.6
            upper, lower = mid - high * half, mid - low * half
            lower = np.maximum(lower, upper + 1.0)  # silence still draws a hairline
            polygon = QPolygonF([QPointF(float(x), float(v)) for x, v in zip(xs, upper)]
                                + [QPointF(float(x), float(v)) for x, v in zip(xs[::-1], lower[::-1])])  # fmt: skip
            fill = QColor(color if not dark else color.lighter(118))
            fill.setAlpha(80 if dim else 235)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.drawPolygon(polygon)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(faint, 1))
        painter.drawLine(QPointF(self.HEADER - 0.5, 0), QPointF(self.HEADER - 0.5, self.height()))
        painter.end()
        return pixmap

    def paintEvent(self, _event) -> None:
        if self._cache is None or self._cache.deviceIndependentSize().toSize() != self.size():
            self._cache = self._render()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache)
        wave = self._wave_rect()
        x = wave.left() + self.position * wave.width()
        painter.setPen(QPen(QColor(ACCENT), 2))
        painter.drawLine(QPointF(x, 4), QPointF(x, self.height()))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT))
        painter.drawPolygon(QPolygonF([QPointF(x - 6, 2), QPointF(x + 6, 2), QPointF(x, 12)]))
        painter.end()

    def resizeEvent(self, _event) -> None:
        self._cache = None

    # mouse ---------------------------------------------------------------------------------
    def _seek_to(self, x: float) -> None:
        wave = self._wave_rect()
        fraction = float(min(max((x - wave.left()) / wave.width(), 0.0), 1.0))
        self.position = fraction
        self.update()
        self.seek.emit(fraction)

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        if pos.x() >= self.HEADER:
            self._scrubbing = True
            self._seek_to(pos.x())
            return
        name = self._row_at(pos.y())
        if name is None:
            return
        solo, mute = self._buttons(list(self.stems).index(name))
        if solo.contains(pos):
            self.solo_clicked.emit(name)
        elif mute.contains(pos):
            self.mute_clicked.emit(name)
        else:
            self.current = name
            self.selected.emit(name)
        self.refresh()

    def mouseMoveEvent(self, event) -> None:
        if self._scrubbing:
            self._seek_to(event.position().x())
        else:
            self.setCursor(Qt.CursorShape.IBeamCursor if event.position().x() >= self.HEADER else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, _event) -> None:
        self._scrubbing = False
