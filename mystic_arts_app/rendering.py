"""Magic-circle texture generation and compositing."""

import math
import random

import cv2
import numpy as np

from . import config


def shift_bgr(color):
    """Apply the configured hue shift to a BGR color."""
    pixel = np.uint8([[color]])
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)
    shift = config.HUE_SHIFTS.get(config.COLOR, 0)
    hsv[0, 0, 0] = (int(hsv[0, 0, 0]) + shift) % 180
    return tuple(int(value) for value in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def build_layers(size):
    """Create the outer ring, middle geometry, and inner star textures."""
    supersampling = 2
    canvas_size = size * supersampling
    center = canvas_size // 2
    big_radius = int(canvas_size * 0.47)
    rng = random.Random(7)
    core = (60, 150, 255)
    middle = (15, 90, 255)
    deep = (0, 50, 215)
    thickness = max(1, int(canvas_size / 600))

    def point(radius, angle):
        return (
            int(center + radius * math.cos(angle)),
            int(center + radius * math.sin(angle)),
        )

    def circle(image, radius_ratio, color, line_thickness):
        cv2.circle(
            image,
            (center, center),
            int(big_radius * radius_ratio),
            color,
            line_thickness,
            cv2.LINE_AA,
        )

    def star(image, sides, step, radius_ratio, offset, color):
        points = [
            point(big_radius * radius_ratio, offset + 2 * math.pi * index / sides)
            for index in range(sides)
        ]
        for index in range(sides):
            cv2.line(
                image,
                points[index],
                points[(index + step) % sides],
                color,
                thickness,
                cv2.LINE_AA,
            )

    def polygon(image, sides, radius_ratio, offset, color):
        points = np.array(
            [
                point(big_radius * radius_ratio, offset + 2 * math.pi * index / sides)
                for index in range(sides)
            ],
            np.int32,
        )
        cv2.polylines(image, [points], True, color, thickness, cv2.LINE_AA)

    ring = np.zeros((canvas_size, canvas_size, 3), np.uint8)
    for radius_ratio, color, line_thickness in (
        (1.00, middle, thickness * 2),
        (0.975, core, thickness),
        (0.80, middle, thickness * 2),
        (0.785, core, thickness),
    ):
        circle(ring, radius_ratio, color, line_thickness)

    for index in range(180):
        angle = index * 2 * math.pi / 180
        inner_radius = big_radius * (0.955 if index % 5 else 0.93)
        cv2.line(
            ring,
            point(inner_radius, angle),
            point(big_radius * 0.975, angle),
            middle,
            thickness,
            cv2.LINE_AA,
        )

    glyph_count = 96
    for glyph in range(glyph_count):
        start_angle = glyph * 2 * math.pi / glyph_count
        end_angle = start_angle + 2 * math.pi / glyph_count * 0.8
        radius_ratio = rng.uniform(0.82, 0.93)
        points = []
        for _ in range(rng.randint(4, 7)):
            radius_ratio = min(
                0.95,
                max(0.81, radius_ratio + rng.uniform(-0.06, 0.06)),
            )
            points.append(point(big_radius * radius_ratio, rng.uniform(start_angle, end_angle)))
        glyph_color = core if glyph % 3 else middle
        cv2.polylines(
            ring,
            [np.array(points, np.int32)],
            False,
            glyph_color,
            thickness,
            cv2.LINE_AA,
        )
        middle_angle = (start_angle + end_angle) / 2
        cv2.line(
            ring,
            point(big_radius * 0.815, middle_angle),
            point(big_radius * 0.945, middle_angle),
            middle,
            1,
            cv2.LINE_AA,
        )

    middle_layer = np.zeros((canvas_size, canvas_size, 3), np.uint8)
    for radius_ratio in (0.70, 0.62, 0.50):
        circle(middle_layer, radius_ratio, middle, thickness)
    star(middle_layer, 9, 4, 0.78, 0.0, core)
    star(middle_layer, 7, 3, 0.68, 0.3, middle)
    star(middle_layer, 8, 3, 0.60, 0.1, core)
    star(middle_layer, 12, 5, 0.50, 0.2, middle)
    for sides, radius_ratio, offset in (
        (4, 0.72, math.pi / 4),
        (4, 0.72, 0),
        (3, 0.66, -math.pi / 2),
        (3, 0.66, math.pi / 2),
    ):
        polygon(middle_layer, sides, radius_ratio, offset, deep)

    inner = np.zeros((canvas_size, canvas_size, 3), np.uint8)
    for radius_ratio in (0.40, 0.30, 0.20, 0.10):
        circle(inner, radius_ratio, core, thickness)
    star(inner, 6, 2, 0.42, 0.0, middle)
    star(inner, 5, 2, 0.34, 0.4, core)
    star(inner, 10, 3, 0.26, 0.1, middle)
    cv2.circle(
        inner,
        (center, center),
        int(big_radius * 0.04),
        core,
        -1,
        cv2.LINE_AA,
    )

    layers = []
    for image in (ring, middle_layer, inner):
        glow_one = cv2.GaussianBlur(image, (0, 0), canvas_size / 150)
        glow_two = cv2.GaussianBlur(image, (0, 0), canvas_size / 60)
        output = cv2.add(image, cv2.convertScaleAbs(glow_one, alpha=0.55))
        output = cv2.add(output, cv2.convertScaleAbs(glow_two, alpha=0.35))
        output = cv2.resize(output, (size, size), interpolation=cv2.INTER_AREA)

        hue_shift = config.HUE_SHIFTS.get(config.COLOR, 0)
        if hue_shift:
            hsv = cv2.cvtColor(output, cv2.COLOR_BGR2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + hue_shift) % 180
            output = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if config.BRIGHTNESS != 1.0:
            output = cv2.convertScaleAbs(output, alpha=config.BRIGHTNESS)
        layers.append(np.ascontiguousarray(output))
    return layers


def add_layer(canvas, image, center, diameter, angle, gain):
    """Scale, rotate, and add one magic-circle layer to the canvas."""
    diameter = int(diameter)
    if diameter < 20:
        return

    interpolation = cv2.INTER_AREA if diameter < image.shape[0] else cv2.INTER_CUBIC
    patch = cv2.resize(image, (diameter, diameter), interpolation=interpolation)
    transform = cv2.getRotationMatrix2D(
        (diameter / 2, diameter / 2),
        angle,
        1.0,
    )
    patch = cv2.warpAffine(
        patch,
        transform,
        (diameter, diameter),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if gain < 0.999:
        patch = cv2.convertScaleAbs(patch, alpha=max(gain, 0))

    height, width = canvas.shape[:2]
    x0 = int(center[0] - diameter / 2)
    y0 = int(center[1] - diameter / 2)
    left, top = max(x0, 0), max(y0, 0)
    right, bottom = min(x0 + diameter, width), min(y0 + diameter, height)
    if right <= left or bottom <= top:
        return

    patch_left = left - x0
    patch_top = top - y0
    patch_right = patch_left + (right - left)
    patch_bottom = patch_top + (bottom - top)
    canvas[top:bottom, left:right] = cv2.add(
        canvas[top:bottom, left:right],
        patch[patch_top:patch_bottom, patch_left:patch_right],
    )
