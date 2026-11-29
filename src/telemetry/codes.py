"""Controller error and warning codes, as data.

Code numbers come from chapter 3 of the UFACTORY Lite 6 Developer Manual V1.11.0 (S = joint servo,
C = control box, warnings 11-14) and the xArm Developer Manual V1.10.0 (G = xArm gripper, which the
Lite 6 manual does not list because the Lite 6 tools are plain digital IO). Titles are the English
titles of the same codes in xArm-Python-SDK 1.18.4 (xarm/core/config/x_code.py), which match the
manual rows; they are copied here so decoding works without a robot connection.
"""

SERVO_ERRORS = {
    0: "Joint Communication Error",
    10: "Current Detection Error",
    11: "Joint Current Overlimit",
    12: "Joint Speed Overlimit",
    14: "Position Command Overlimit",
    15: "Joints Overheat",
    16: "Encoder Initialization Error",
    17: "Single Ring Encoder Error",
    18: "Multi-turn Encoder Error",
    19: "Low Battery Voltage",
    20: "Driver IC Hardware Error",
    21: "Driver IC Initialization Error",
    22: "Encoder Configuration Error",
    23: "Large Motor Position Deviation",
    26: "Joint N Positive Overrun",
    27: "Joint N Negative Overrun",
    28: "Joint Commands Error",
    33: "Drive Overloaded",
    34: "Motor Overload",
    35: "Motor Type Error",
    36: "Driver Type Error",
    39: "Joint Voltage Overload",
    40: "Joint Voltage Insufficient",
    49: "EEPROM Read and Write Error",
    52: "Motor Angle Initialization Error",
}

CONTROLLER_ERRORS = {
    1: "The Emergency Stop Button on the Control Box is pushed in to stop",
    2: "The Emergency IO of the Control Box is triggered",
    3: "The Emergency Stop Button of the Three-state Switch is pressed",
    11: "Servo motor 1 error",
    12: "Servo motor 2 error",
    13: "Servo motor 3 error",
    14: "Servo motor 4 error",
    15: "Servo motor 5 error",
    16: "Servo motor 6 error",
    17: "Servo motor 7 error",
    19: "End Effector Communication Error",
    21: "Kinematic Error",
    22: "Self-Collision Error",
    23: "Joints Angle Exceed Limit",
    24: "Speed Exceeds Limit",
    25: "Planning Error",
    26: "Linux RT Error",
    27: "Command Reply Error",
    29: "Other Errors",
    30: "Feedback Speed Exceeds limit",
    31: "Collision Caused Abnormal Current",
    32: "Three-point drawing circle calculation error",
    33: "Controller GPIO Error",
    34: "Recording Timeout",
    35: "Safety Boundary Limit",
    36: "The number of delay commands exceeds the limit",
    37: "Abnormal movement in Manual Mode",
    38: "Abnormal Joint Angle",
    39: "Abnormal Communication Between Master and Slave IC of Power Board",
    111: "Control Box External 485 Device Communication Error",
}

CONTROLLER_WARNINGS = {
    11: "Buffer overflow (controller command cache is full)",
    12: "Command parameter abnormal",
    13: "Unknown command",
    14: "Command has no solution",
}

GRIPPER_ERRORS = {
    9: "Gripper Current Detection Error",
    11: "Gripper Current Overlimit",
    12: "Gripper Speed Overlimit",
    14: "Gripper Position Command Overlimit",
    15: "Gripper EEPROM Read and Write Error",
    20: "Gripper Driver IC Hardware Error",
    21: "Gripper Driver IC Initialization Error",
    23: "Gripper Large Motor Position Deviation",
    25: "Gripper Command Over Software Limit",
    26: "Gripper Feedback Position Software Limit",
    33: "Gripper Drive Overloaded",
    34: "Gripper Motor Overload",
    36: "Gripper Driver Type Error",
}

_TABLES = {"S": SERVO_ERRORS, "C": CONTROLLER_ERRORS, "W": CONTROLLER_WARNINGS, "G": GRIPPER_ERRORS}


def describe(kind, code):
    """Human label for a code: describe('C', 31) -> 'C31 Collision Caused Abnormal Current'.

    `kind` is 'C' (controller error), 'W' (controller warning), 'S' (joint servo) or 'G' (gripper).
    Code 0 means "no error" for C and W. Unknown codes are labelled as such, never guessed.
    """
    code = int(code)
    if code == 0 and kind in ("C", "W"):
        return "OK"
    title = _TABLES[kind].get(code)
    if title is None:
        return f"{kind}{code} (not in the manual table)"
    return f"{kind}{code} {title}"


def error_label(code):
    return describe("C", code)


def warn_label(code):
    return describe("W", code)
