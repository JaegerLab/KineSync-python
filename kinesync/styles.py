"""Colors shared by all windows (RGB 0-255), so each kind of data looks the
same everywhere. Magenta is reserved for event markers."""


def _rgb(r, g, b):
    return (round(r * 255), round(g * 255), round(b * 255))


BLUE_DARK = _rgb(0.00, 0.24, 0.62)
GREEN = _rgb(0.10, 0.62, 0.15)
ORANGE = _rgb(1.00, 0.50, 0.00)
YELLOW = _rgb(0.90, 0.80, 0.00)
BLACK = (0, 0, 0)
RED = _rgb(0.80, 0.00, 0.00)

MAGENTA = (255, 0, 255)
EVENT = MAGENTA           # event circles in every viewer and the video (reserved)
EVENT_WIDTH = 2
LEFT_AXIS = _rgb(0.15, 0.15, 0.15)
TIMELINE = BLACK          # cursor at the current time
RAW = BLUE_DARK           # raw ephys data
PROCESSED = GREEN
DIGITAL = YELLOW          # digital channel, right axis
ERROR_TEXT = RED

BLUE_LIGHT = _rgb(0.35, 0.66, 1.00)
GREY = _rgb(0.55, 0.55, 0.55)
CYAN = (0, 255, 255)
BAD_RED = _rgb(0.85, 0.10, 0.10)

# Pose traces
X_COLOR = BLUE_DARK
Y_COLOR = BLUE_LIGHT
P_COLOR = YELLOW
POSE_MARKER = CYAN        # '+' at the selected body part in the video
POSE_PREVIEW = GREEN      # 'o' at the Pose Fix preview in the video

# Pose Fix overlay: (name in the legend, symbol, color, filled)
INTERP = GREEN            # interpolated trajectory (dotted)
JUMP = ORANGE             # jumps (dashed)
FIX_LAYERS = {
    "good":       ("Accepted", "o", GREEN, False),
    "userGood":   ("User confirmed", "o", GREEN, True),
    "bad":        ("Rejected", "x", BAD_RED, False),
    "quest":      ("Questionable", "x", GREY, False),
    "userBad":    ("User rejected", "star", BAD_RED, False),
    "unflag":     ("Undetermined", "o", GREY, False),
    "userAdd":    ("User added", "+", GREEN, False),
    "userRemove": ("User removed", "s", BAD_RED, False),
}
ATTN_LAYERS = {
    "attnConflict": ("Attn: conflict", ORANGE),
    "attnLongBad":  ("Attn: long bad", BAD_RED),
    "attnInterp":   ("Attn: long interp", GREEN),
}
LABEL_LAYERS = ("good", "userGood", "bad", "quest", "userBad", "unflag", "userAdd", "userRemove")
MARK_SIZE = 7
ATTN_SIZE = 14
LONG_BAD_FRAC = 1 / 3     # long rejected stretch: >= this x seed width
LONG_INTERP_FRAC = 1      # long interpolation: >= this x seed width
SNAP_PX = 6               # ctrl-click snaps to a jump within this many pixels

# Behavior and Edit Mask
BLUE_GREY = _rgb(0.66, 0.80, 1.00)
MASKED = BLUE_DARK        # trace inside the mask (analysed)
UNMASKED = BLUE_GREY      # trace outside the mask
THRESH = BLUE_DARK        # threshold (dotted)
MASK_PREVIEW_GOOD = BLACK
MASK_PREVIEW_BAD = GREY
MASK_PREVIEW_THRESH = BLACK
ETA = BLACK               # ETA line, control mean and band
