from enum import IntEnum


class Actions(IntEnum):
    LEFT = 0
    RIGHT = 1
    SOFT_DROP = 2
    ROTATE_CW = 3
    ROTATE_CCW = 4
    HARD_DROP = 5
    HOLD = 6
    NO_OP = 7
