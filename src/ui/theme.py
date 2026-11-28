"""Colours and type for the operator shell (BGR, as OpenCV wants them).

Two rules, in this order:
1. Colour means state (ISA-101 "high performance HMI"): normal operation is drawn in neutrals,
   amber is a warning, red is an alarm (HALTED, controller error). Nothing else is red or amber.
2. The frame around the data follows the FrED Factory look (Tecnologico de Monterrey x MIT):
   light grey surfaces, white panels, Tec blue for the chrome (top bar, active view, panel titles),
   dark navy text. The blue never signals a state.
"""
import cv2


def bgr(hex_rgb):
    v = hex_rgb.lstrip("#")
    return (int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16))


# Brand chrome
TEC_BLUE = bgr("#1F3FA6")
TEC_BLUE_DARK = bgr("#14297A")
TEC_BLUE_SOFT = bgr("#DDE4F7")
ON_BLUE = bgr("#FFFFFF")
ON_BLUE_MUTED = bgr("#B9C6EE")

# Surfaces and text
DESK = bgr("#E4E7EC")      # behind every panel
PANEL = bgr("#FFFFFF")
PANEL_ALT = bgr("#F3F5F8")
RULE = bgr("#C9CED7")
INK = bgr("#1A2033")       # primary text
INK_MUTED = bgr("#5A6378")
INK_DIM = bgr("#98A0B0")
VIDEO_BG = bgr("#11141C")

# State colours: the only saturated colours apart from the brand blue
WARN = bgr("#C77700")
WARN_SOFT = bgr("#FCEBCF")
ALARM = bgr("#C8102E")
ALARM_SOFT = bgr("#F9D9DE")

# Data marks
COMMANDED = INK            # what the bridge asks for
REPORTED = bgr("#6F86D6")  # what the controller reports (a lighter brand blue, not a state)
TRAIL_CMD = bgr("#8D94A6")
TRAIL_REP = bgr("#B7C3EA")

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
S_SMALL, S_BODY, S_TITLE, S_BIG = 0.38, 0.45, 0.42, 0.78
