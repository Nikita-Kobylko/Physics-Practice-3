"""Run the Tkinter demonstration or the command-line physics simulation."""

import argparse
from math import isfinite

from interface import show_demo
from physics import (
    PHYSICS_HZ, PROJECTILE_HEIGHT, SCENES, START_SPEED, STEP_FUNCTIONS,
    WALL_BOTTOM, State, make_scene, step_arena,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", type=int, default=PHYSICS_HZ, help="physics frequency in Hz")
    parser.add_argument("--speed", type=float, default=START_SPEED,
                        help="initial velocity in px/s in the wall scene")
    parser.add_argument("--mode", choices=STEP_FUNCTIONS, default="discrete")
    parser.add_argument("--scene", choices=SCENES, default="wall")
    parser.add_argument("--steps", type=int, default=1, help="number of steps for headless mode")
    parser.add_argument("--headless", action="store_true", help="print the simulation result")
    args = parser.parse_args()
    if args.hz <= 0:
        parser.error("--hz must be positive")
    if not isfinite(args.speed):
        parser.error("--speed must be finite")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.headless:
        if args.scene != "wall":
            arena = make_scene(args.scene)
            bodies = arena.ordinary + arena.fast
            initial = [(body.x, body.y) for body in bodies]
            for _ in range(args.steps):
                step_arena(arena, args.mode, 1 / args.hz)
            max_drift = max(max(abs(body.x - x), abs(body.y - y))
                            for body, (x, y) in zip(bodies, initial))
            print(f"steps={arena.steps} fixed={len(arena.fixed)} ordinary={len(arena.ordinary)}"
                  f" fast={len(arena.fast)} mixed_hits={arena.mixed_hits} substeps={arena.substeps}"
                  f" max_final_displacement_px={max_drift:.6f}")
            return
        state = State(vx=args.speed)
        for _ in range(args.steps):
            if state.y + PROJECTILE_HEIGHT >= WALL_BOTTOM:
                break
            STEP_FUNCTIONS[args.mode](state, 1 / args.hz)
        contact = f" hit_time_ms={state.hit_time * 1000:.6f}" if state.hit_time is not None else ""
        substeps = f" substeps={state.substeps}" if args.mode == "multirate" else ""
        if state.hit_substep is not None:
            substeps += f" hit_substep={state.hit_substep}"
        print(f"step={state.steps} x={state.x:.6f} vx={state.vx:.6f}"
              f" event={state.event or '-'}{contact}{substeps}")
    else:
        show_demo(args.hz, args.speed, args.mode, args.scene)


if __name__ == "__main__":
    main()
