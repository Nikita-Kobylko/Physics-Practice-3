"""Замеры физики без отрисовки. Один кадр замера соответствует одному основному шагу."""

import argparse
import csv
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from physics import PHYSICS_HZ, START_SPEED, STEP_FUNCTIONS, State, make_scene, step_arena


def sample_wall(mode: str, dt: float, speed: float, frames: int) -> tuple:
    step = STEP_FUNCTIONS[mode]
    elapsed_ns = 0
    previous = None
    identical = True
    for _ in range(frames):
        # В тесте со стенкой каждый измеряемый шаг начинается из одной позиции перед препятствием.
        state = State(x=410, vx=speed)
        start = perf_counter_ns()
        step(state, dt)
        elapsed_ns += perf_counter_ns() - start
        if previous is not None and state != previous:
            identical = False
        previous = state
    return elapsed_ns / frames / 1_000_000, state, identical


def sample_arena(mode: str, dt: float, frames: int, with_projectiles: bool) -> tuple:
    arena = make_scene("arena" if with_projectiles else "stack")
    if not with_projectiles:
        # Замеры устойчивости начинаются после оседания кубиков.
        for _ in range(180):
            step_arena(arena, mode, dt)
    arena.substeps = 0
    initial = [(body.x, body.y) for body in arena.ordinary]
    max_drift = 0.0
    elapsed_ns = 0
    for _ in range(frames):
        start = perf_counter_ns()
        step_arena(arena, mode, dt)
        elapsed_ns += perf_counter_ns() - start
        if not with_projectiles:
            max_drift = max(max_drift, *(max(abs(body.x - x), abs(body.y - y))
                            for body, (x, y) in zip(arena.ordinary, initial)))
    return elapsed_ns / frames / 1_000_000, arena, max_drift


def bench(repeats: int, arena_frames: int, wall_frames: int) -> list[dict]:
    rows = []
    dt = 1 / PHYSICS_HZ
    for scene in ("wall", "arena", "stack"):
        for mode in STEP_FUNCTIONS:
            frames = wall_frames if scene == "wall" else arena_frames
            if scene == "wall":
                samples = [sample_wall(mode, dt, START_SPEED, frames) for _ in range(repeats)]
                state = samples[0][1]
                details = {
                    "wall_result_2000": state.event,
                    "wall_x_2000_px": round(state.x, 6),
                    "wall_result_4800": sample_wall(mode, dt, 4800, 2)[1].event,
                    "stack_max_drift_px": "",
                    "fast_ordinary_impulses": "",
                }
                stable = all(same for _, _, same in samples)
                substeps = state.substeps
            else:
                samples = [
                    sample_arena(mode, dt, frames, scene == "arena") for _ in range(repeats)
                ]
                state = samples[0][1]
                details = {
                    "wall_result_2000": "",
                    "wall_x_2000_px": "",
                    "wall_result_4800": "",
                    "stack_max_drift_px": round(max(s[2] for s in samples), 6)
                    if scene == "stack" else "",
                    "fast_ordinary_impulses": state.mixed_hits if scene == "arena" else "",
                }
                stable = True
                substeps = state.substeps / frames
            frame_times = [sample[0] for sample in samples]
            rows.append({
                "scene": scene,
                "mode": mode,
                "frames_per_repeat": frames,
                "repeats": repeats,
                "median_ms_per_frame": round(median(frame_times), 6),
                "min_ms_per_frame": round(min(frame_times), 6),
                "max_ms_per_frame": round(max(frame_times), 6),
                "substeps_per_frame": substeps,
                "deterministic": stable and all(sample[1] == state for sample in samples),
                **details,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--arena-frames", type=int, default=360)
    parser.add_argument("--wall-frames", type=int, default=4000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.arena_frames, args.wall_frames) < 1:
        parser.error("All sample counts must be positive")
    rows = bench(args.repeats, args.arena_frames, args.wall_frames)
    print(f"Python {platform.python_version()}, {platform.system()} {platform.release()}")
    for row in rows:
        print(f"{row['scene']:5} {row['mode']:9} {row['median_ms_per_frame']:.6f} ms/frame"
              f", identical state: {row['deterministic']}")
    if args.output:
        with args.output.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
