"""Hand landmark helpers and animated track state."""

import math
import random

from . import config


def palm_info(landmarks, width, height):
    """Return the shifted palm center and a hand-size estimate."""
    palm_indices = (0, 5, 9, 13, 17)
    center_x = sum(landmarks[index].x for index in palm_indices) / len(palm_indices) * width
    center_y = sum(landmarks[index].y for index in palm_indices) / len(palm_indices) * height

    wrist_x = landmarks[0].x * width
    wrist_y = landmarks[0].y * height
    middle_x = landmarks[9].x * width
    middle_y = landmarks[9].y * height
    center_x += (middle_x - wrist_x) * config.PALM_SHIFT
    center_y += (middle_y - wrist_y) * config.PALM_SHIFT

    length = math.hypot(middle_x - wrist_x, middle_y - wrist_y)
    width_estimate = math.hypot(
        (landmarks[5].x - landmarks[17].x) * width,
        (landmarks[5].y - landmarks[17].y) * height,
    )
    return (center_x, center_y), max(length, width_estimate * 1.2)


def is_palm_open(landmarks):
    """Return True when at least three fingers are extended."""
    def distance(a, b):
        return math.hypot(
            landmarks[a].x - landmarks[b].x,
            landmarks[a].y - landmarks[b].y,
        )

    fingers = ((8, 6), (12, 10), (16, 14), (20, 18))
    extended = sum(
        1
        for tip, pip in fingers
        if distance(tip, 0) > distance(pip, 0)
    )
    return extended >= 3


class Track:
    def __init__(self, x, y, radius):
        self.x = x
        self.y = y
        self.r = radius
        self.appear = 0.0
        self.angles = [random.uniform(0, 360) for _ in range(3)]
        self.active = True


class Spark:
    __slots__ = ("x", "y", "vx", "vy", "life", "max", "size")

    def __init__(self, x, y, vx, vy, life, size):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max = life
        self.size = size
