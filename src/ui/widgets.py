"""Small drawing primitives for the operator shell. Pure functions over a BGR canvas."""
import cv2
import numpy as np

from ui import theme as T


_recorder = None  # a list while the shell records what it drew (tests read it)


def record_texts(enabled):
    global _recorder
    out = _recorder
    _recorder = [] if enabled else None
    return out or []


def text(img, s, x, y, color=T.INK, scale=T.S_BODY, bold=False):
    if _recorder is not None:
        _recorder.append(s)
    cv2.putText(img, s, (int(x), int(y)), T.FONT_BOLD if bold else T.FONT, scale, color, 1, cv2.LINE_AA)


def text_width(s, scale=T.S_BODY, bold=False):
    (w, _), _ = cv2.getTextSize(s, T.FONT_BOLD if bold else T.FONT, scale, 1)
    return w


def text_right(img, s, x_right, y, color=T.INK, scale=T.S_BODY, bold=False):
    text(img, s, x_right - text_width(s, scale, bold), y, color, scale, bold)


def fill(img, x, y, w, h, color):
    if w < 1 or h < 1:
        return
    cv2.rectangle(img, (int(x), int(y)), (int(x + w) - 1, int(y + h) - 1), color, -1)


def outline(img, x, y, w, h, color):
    cv2.rectangle(img, (int(x), int(y)), (int(x + w) - 1, int(y + h) - 1), color, 1)


def panel(img, x, y, w, h, title, right="", state=None):
    """A white card with a title row. `state` ('warn' / 'alarm') tints the title row; otherwise
    the title is brand blue on white. Returns the content origin (x, y) and its width."""
    fill(img, x, y, w, h, T.PANEL)
    outline(img, x, y, w, h, T.RULE)
    if state == "alarm":
        fill(img, x, y, w, 24, T.ALARM)
        title_c, right_c = T.ON_BLUE, T.ON_BLUE
    elif state == "warn":
        fill(img, x, y, w, 24, T.WARN_SOFT)
        fill(img, x, y, 4, 24, T.WARN)
        title_c, right_c = T.INK, T.INK_MUTED
    else:
        fill(img, x, y, 4, 24, T.TEC_BLUE)
        title_c, right_c = T.TEC_BLUE, T.INK_MUTED
    text(img, title, x + 12, y + 16, title_c, T.S_TITLE, bold=True)
    if right:
        text_right(img, right, x + w - 10, y + 16, right_c, T.S_SMALL)
    cv2.line(img, (int(x), int(y + 24)), (int(x + w) - 1, int(y + 24)), T.RULE, 1)
    return x + 12, y + 24, w - 24


def row(img, x, y, w, label, value, color=T.INK):
    text(img, label, x, y, T.INK_MUTED)
    text_right(img, value, x + w, y, color)


def bar(img, x, y, w, h, fraction, color=T.INK, track=T.PANEL_ALT, mark=None):
    fill(img, x, y, w, h, track)
    outline(img, x, y, w, h, T.RULE)
    f = 0.0 if fraction is None or not np.isfinite(fraction) else float(np.clip(fraction, 0, 1))
    if f > 0:
        fill(img, x + 1, y + 1, (w - 2) * f, h - 2, color)
    if mark is not None:
        mx = int(x + w * mark)
        cv2.line(img, (mx, int(y) - 2), (mx, int(y + h) + 1), T.INK_MUTED, 1)


def centred_bar(img, x, y, w, h, value, limit, color=T.INK):
    """A bar that grows left or right from the centre, for signed values against +/- limit."""
    fill(img, x, y, w, h, T.PANEL_ALT)
    outline(img, x, y, w, h, T.RULE)
    mid = x + w / 2
    cv2.line(img, (int(mid), int(y)), (int(mid), int(y + h) - 1), T.INK_DIM, 1)
    if value is None or not np.isfinite(value):
        return
    f = float(np.clip(value / limit, -1, 1))
    x0, x1 = sorted((mid, mid + f * (w / 2 - 1)))
    fill(img, x0, y + 1, max(1, x1 - x0), h - 2, color)


def sparkline(img, x, y, w, h, values, lo=None, hi=None, color=T.INK, ref=None):
    fill(img, x, y, w, h, T.PANEL_ALT)
    v = np.asarray([a for a in values if a is not None], dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        text(img, "no data", x + 6, y + h / 2 + 4, T.INK_DIM, T.S_SMALL)
        return
    lo = float(np.min(v)) if lo is None else lo
    hi = float(np.max(v)) if hi is None else hi
    if hi - lo < 1e-9:
        hi = lo + 1.0
    if ref is not None and lo <= ref <= hi:
        ry = int(y + h - 1 - (ref - lo) / (hi - lo) * (h - 2))
        cv2.line(img, (int(x), ry), (int(x + w) - 1, ry), T.RULE, 1)
    xs = np.linspace(x + 1, x + w - 2, v.size)
    ys = y + h - 1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (h - 2)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)


def chip(img, x, y, label, on=None, active=False, h=24):
    """A key chip in the dock. `on` draws a filled (on) or hollow (off) dot. Returns (x_end, rect)."""
    w = text_width(label, T.S_SMALL) + 20 + (16 if on is not None else 0)
    fill(img, x, y, w, h, T.TEC_BLUE_SOFT if active else T.PANEL)
    outline(img, x, y, w, h, T.RULE)
    text(img, label, x + 10, y + h - 8, T.INK if on is not False else T.INK_MUTED, T.S_SMALL)
    if on is not None:
        c = (int(x + w - 14), int(y + h / 2))
        cv2.circle(img, c, 4, T.TEC_BLUE if on else T.INK_DIM, -1 if on else 1, cv2.LINE_AA)
    return x + w + 6, (x, y, w, h)


def status_dot(img, x, y, state):
    """'ok' filled navy, 'off' hollow, 'warn' amber, 'alarm' red."""
    color = {"ok": T.INK, "off": T.INK_DIM, "warn": T.WARN, "alarm": T.ALARM}[state]
    cv2.circle(img, (int(x), int(y)), 5, color, -1 if state != "off" else 1, cv2.LINE_AA)


def paste_fit(canvas, image, x, y, w, h, bg=T.VIDEO_BG):
    """Letterbox `image` into the w x h box at (x, y) of `canvas`, keeping its aspect."""
    ih, iw = image.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
    if nw < w or nh < h:
        canvas[y:y + h, x:x + w] = bg
    cv2.resize(image, (nw, nh), dst=canvas[oy:oy + nh, ox:ox + nw], interpolation=cv2.INTER_LINEAR)


def fmt(v, digits=1, unit=""):
    if v is None:
        return "--"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return "--"
    return f"{f:.{digits}f}{unit}"
