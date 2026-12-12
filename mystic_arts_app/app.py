"""Camera loop and frame compositing."""

import math
import random
import time

import cv2
import mediapipe as mp
import numpy as np

from . import config
from .rendering import add_layer, build_layers, shift_bgr
from .tracking import Spark, Track, is_palm_open, palm_info


def main():
    layers = build_layers(config.CIRCLE_RESOLUTION)
    spark_colors = [
        shift_bgr((120, 210, 255)),
        shift_bgr((50, 150, 255)),
    ]

    capture = cv2.VideoCapture(config.CAMERA_INDEX)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not capture.isOpened():
        print("Could not open camera. Try CAMERA_INDEX = 1.")
        return

    tracks = []
    sparks = []
    require_open_palm = config.ONLY_WHEN_PALM_OPEN
    previous_time = time.time()

    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        max_num_hands=config.MAX_HANDS,
        model_complexity=config.MODEL_COMPLEXITY,
        min_detection_confidence=config.DETECTION_CONFIDENCE,
        min_tracking_confidence=config.DETECTION_CONFIDENCE,
    ) as hands:
        while True:
            received, frame = capture.read()
            if not received:
                print("Camera frame not received.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            current_time = time.time()
            delta_time = min(current_time - previous_time, 0.1)
            previous_time = current_time

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            hand_list = result.multi_hand_landmarks or []

            for track in tracks:
                track.active = False

            for hand in hand_list:
                landmarks = hand.landmark
                if require_open_palm and not is_palm_open(landmarks):
                    continue

                (center_x, center_y), size = palm_info(
                    landmarks,
                    width,
                    height,
                )
                radius = size * config.SIZE_SCALE

                nearest_track = None
                nearest_distance = 1e9
                for track in tracks:
                    if track.active:
                        continue
                    distance = math.hypot(track.x - center_x, track.y - center_y)
                    if distance < nearest_distance:
                        nearest_track = track
                        nearest_distance = distance

                if nearest_track is not None and nearest_distance < max(width, height) * 0.35:
                    smoothing = 1 - config.SMOOTHING
                    nearest_track.x += (center_x - nearest_track.x) * smoothing
                    nearest_track.y += (center_y - nearest_track.y) * smoothing
                    nearest_track.r += (radius - nearest_track.r) * smoothing
                    nearest_track.active = True
                else:
                    tracks.append(Track(center_x, center_y, radius))

            circle_layer = np.zeros_like(frame)
            pulse_time = current_time * 4

            for track in tracks[:]:
                if track.active:
                    track.appear = min(
                        1.0,
                        track.appear + delta_time * config.APPEAR_SPEED,
                    )
                else:
                    track.appear -= delta_time * config.FADE_SPEED
                    if track.appear <= 0:
                        tracks.remove(track)
                        continue

                ease = 1 - (1 - track.appear) ** 3
                spin_boost = 1 + 5 * (1 - ease)
                radius = track.r * ease * (
                    1 + 0.03 * math.sin(pulse_time + track.x * 0.01)
                )

                for index in range(3):
                    track.angles[index] += (
                        config.LAYER_SPEEDS[index] * spin_boost * delta_time
                    )
                    add_layer(
                        circle_layer,
                        layers[index],
                        (track.x, track.y),
                        2 * radius,
                        track.angles[index],
                        ease,
                    )

                if (
                    config.SPARKS_ENABLED
                    and track.active
                    and track.appear > 0.5
                ):
                    for _ in range(random.randint(2, 5)):
                        angle = random.uniform(0, 2 * math.pi)
                        spark_radius = radius * random.uniform(0.85, 1.0)
                        speed = random.uniform(30, 160)
                        tangent = random.uniform(-60, 60)
                        sparks.append(
                            Spark(
                                track.x + spark_radius * math.cos(angle),
                                track.y + spark_radius * math.sin(angle),
                                speed * math.cos(angle) - tangent * math.sin(angle),
                                speed * math.sin(angle) + tangent * math.cos(angle) - 20,
                                random.uniform(0.4, 1.3),
                                random.choice((1, 1, 2, 3)),
                            )
                        )

            living_sparks = []
            for spark in sparks:
                spark.life -= delta_time
                if spark.life <= 0:
                    continue

                spark.x += spark.vx * delta_time
                spark.y += spark.vy * delta_time
                spark.vx *= 0.97
                spark.vy *= 0.97

                remaining = spark.life / spark.max
                color = spark_colors[0] if remaining > 0.5 else spark_colors[1]
                color = tuple(
                    int(value * min(1.0, remaining * 1.5))
                    for value in color
                )
                cv2.circle(
                    circle_layer,
                    (int(spark.x), int(spark.y)),
                    spark.size,
                    color,
                    -1,
                    cv2.LINE_AA,
                )
                living_sparks.append(spark)
            sparks = living_sparks[-800:]

            output = cv2.add(frame, circle_layer)
            if config.GLOW > 0:
                small_layer = cv2.resize(
                    circle_layer,
                    (width // 4, height // 4),
                    interpolation=cv2.INTER_AREA,
                )
                glow = cv2.GaussianBlur(small_layer, (0, 0), 5)
                glow = cv2.resize(
                    glow,
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
                output = cv2.add(
                    output,
                    cv2.convertScaleAbs(glow, alpha=config.GLOW * 1.5),
                )

            cv2.imshow("Mystic Arts", output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("o"):
                require_open_palm = not require_open_palm

    capture.release()
    cv2.destroyAllWindows()
