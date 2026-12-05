"""Окно Tkinter, отрисовка сцен и управление симуляцией."""

from time import perf_counter

import tkinter as tk
from tkinter import ttk

from physics import (
    ARENA_HEIGHT, ARENA_WIDTH, FAST_SUBSTEPS, PAIR_SCENES, PROJECTILE_HEIGHT,
    PROJECTILE_WIDTH, PROJECTILE_Y, SCENES, STEP_FUNCTIONS, WALL_BOTTOM,
    WALL_GRAVITY, WALL_TOP, WALL_WIDTH, WALL_X, Body, State, make_scene, step_arena,
)


ORDINARY_COLOR = "#75d1ff"
FAST_COLOR = "#f184cf"
FIXED_COLOR = "#aaa0ff"
SUCCESS_COLOR = "#88e2ac"
MISS_COLOR = "#ffad82"
MODE_LABELS = {"discrete": "Дискретная проверка", "multirate": "Multi-rate simulation", "ccd": "CCD"}


def show_demo(hz: int, speed: float) -> None:
    dt = 1 / hz
    state = State(vx=speed)
    trail = [(state.x, state.y)]
    running = False
    accumulator = 0.0
    last_tick = perf_counter()
    frame_ms = 0.0
    frame_steps = 0
    frame_substeps = 0
    ordinary_x: list[float] = []
    fast_x: list[float] = []
    width, height = ARENA_WIDTH, ARENA_HEIGHT

    root = tk.Tk()
    root.title("Практическая работа 3 · Обнаружение столкновений")
    root.resizable(False, False)
    panel = ttk.Frame(root, padding=(16, 12))
    panel.pack()
    title = tk.StringVar()
    ttk.Label(panel, textvariable=title, font=("Segoe UI", 16, "bold")).pack(anchor="w")
    scene = tk.StringVar(value="wall")
    mode = tk.StringVar(value="discrete")
    arena = make_scene(scene.get())
    pair_incoming = [body.vx for body in arena.fast + arena.ordinary]
    modes = ttk.Frame(panel)
    modes.pack(anchor="w", pady=(5, 0))
    scenes = ttk.Frame(panel)
    scenes.pack(anchor="w", pady=(4, 0))
    slow = tk.BooleanVar(value=True)
    canvas = tk.Canvas(panel, width=width, height=height, bg="#101b2a", highlightthickness=0)
    canvas.pack(pady=(8, 8))
    stats = tk.StringVar()
    ttk.Label(panel, textvariable=stats, font=("Consolas", 11)).pack(anchor="w")
    timing = tk.StringVar()
    ttk.Label(panel, textvariable=timing, font=("Consolas", 10)).pack(anchor="w")
    rate_panel = ttk.Frame(panel)
    rate_title = tk.StringVar()
    ttk.Label(rate_panel, textvariable=rate_title, font=("Segoe UI", 10, "bold")).pack(anchor="w")
    ordinary_trace = tk.StringVar()
    fast_trace = tk.StringVar()
    ttk.Label(rate_panel, textvariable=ordinary_trace, foreground="#075784",
              font=("Consolas", 10)).pack(anchor="w")
    ttk.Label(rate_panel, textvariable=fast_trace, foreground="#96205e",
              font=("Consolas", 10)).pack(anchor="w")
    controls = ttk.Frame(panel)
    controls.pack(anchor="w", pady=(8, 0))

    def cue(message: str, color: str = "#d9e6f3") -> None:
        canvas.create_text(22, 54, anchor="w", fill=color, text=message,
                           font=("Segoe UI", 11))

    def draw_wall() -> None:
        if len(trail) > 1:
            points = [(x + PROJECTILE_WIDTH / 2, y + PROJECTILE_HEIGHT / 2) for x, y in trail]
            canvas.create_line(points, fill="#ab739a", width=2, dash=(4, 3))
        canvas.create_rectangle(WALL_X, WALL_TOP, WALL_X + WALL_WIDTH,
                                WALL_BOTTOM, fill=FIXED_COLOR, outline="")
        canvas.create_rectangle(state.x, state.y, state.x + PROJECTILE_WIDTH,
                                state.y + PROJECTILE_HEIGHT, fill=FAST_COLOR, outline="")
        if state.vx:
            center = state.x + PROJECTILE_WIDTH / 2
            arrow_y = state.y + PROJECTILE_HEIGHT + 11
            direction = 1 if state.vx > 0 else -1
            canvas.create_line(center, arrow_y, center + 24 * direction, arrow_y,
                               arrow="last", fill=FAST_COLOR, width=2)
        canvas.create_text(WALL_X + 11, WALL_TOP - 13, anchor="w", fill=FIXED_COLOR,
                           text=f"Стенка {WALL_WIDTH:g} px", font=("Segoe UI", 11))
        if state.contact_y is not None:
            canvas.create_oval(WALL_X - 4, state.contact_y - 4, WALL_X + 4, state.contact_y + 4,
                               fill=SUCCESS_COLOR, outline="")
        if state.hit_time is not None:
            canvas.create_text(WALL_X + 14, PROJECTILE_Y - 10, anchor="w", fill=FIXED_COLOR,
                               text=f"Контакт: {state.hit_time * 1000:.2f} мс от начала шага",
                               font=("Segoe UI", 10))
        elif state.hit_substep is not None:
            canvas.create_text(WALL_X + 14, PROJECTILE_Y - 10, anchor="w", fill=FIXED_COLOR,
                               text=f"Контакт замечен на подшаге {state.hit_substep} из {FAST_SUBSTEPS}",
                               font=("Segoe UI", 10))
        if state.event.startswith("Отскок"):
            cue("СТОЛКНОВЕНИЕ · Отскок от стенки и падение.", SUCCESS_COLOR)
        elif state.event == "Туннелирование":
            cue("ТУННЕЛИРОВАНИЕ · Снаряд прошёл сквозь стенку.", MISS_COLOR)
        else:
            cue(f"Полёт снаряда · начальная скорость {speed:+.0f} пикс/с")
        stats.set(f"Шаг {state.steps}   x = {state.x:.2f} px   vx = {state.vx:+.0f} px/с"
                  f"   {state.event or 'Контакта нет'}")

    def draw_arena() -> None:
        for bodies, color in ((arena.fixed, FIXED_COLOR), (arena.ordinary, ORDINARY_COLOR),
                              (arena.fast, FAST_COLOR)):
            for body in bodies:
                canvas.create_rectangle(body.x, body.y, body.x + body.w, body.y + body.h,
                                        fill=color, outline="#101b2a")
        current = scene.get()
        if current in PAIR_SCENES:
            bodies = arena.fast + arena.ordinary
            collided = any(abs(body.vx - before) > 1e-6
                           for body, before in zip(bodies, pair_incoming))
            for index, body in enumerate(bodies):
                center = body.x + body.w / 2
                level = body.y - 16 if index == 0 or body.y > 242 else body.y + body.h + 20
                if body.vx:
                    canvas.create_line(center, level, center + 32 * (1 if body.vx > 0 else -1),
                                       level, arrow="last", fill="white", width=2)
                canvas.create_text(center, level + (-17 if level < body.y else 17),
                                   text=f"{body.vx:+.0f} пикс/с", fill="white")
            if collided:
                cue("УДАР ПОДТВЕРЖДЁН · Тела обменялись импульсом.", SUCCESS_COLOR)
            else:
                cue("Два тела движутся навстречу друг другу.")
        elif current == "stack":
            settled = all(abs(b.vy) < 3 and abs(b.y - (268 - (i % 5 + 1) * 22)) < 1
                          for i, b in enumerate(arena.ordinary))
            cue("РАВНОВЕСИЕ · Стек из 15 кубов на неподвижной опоре." if settled else
                "Оседание стека под действием силы тяжести.",
                SUCCESS_COLOR if settled else ORDINARY_COLOR)
        elif current == "supports":
            cue("Пять неподвижных опор · Падающие тела образуют столбики.")
        else:
            cue("Снаряды передали импульс блокам." if arena.mixed_hits else
                "Шесть неподвижных опор, двадцать обычных и три быстрых тела.",
                SUCCESS_COLOR if arena.mixed_hits else FAST_COLOR)
        stats.set(f"Шаг {arena.steps}   Импульсов между группами: {arena.mixed_hits}")

    def show_rate_trace() -> bool:
        return scene.get() != "wall" and mode.get() == "multirate" and bool(arena.ordinary and arena.fast)

    def format_rate_trace(group: str, rate: int, positions: list[float]) -> str:
        if not positions:
            return f"{group}  ·  {rate} Гц"
        coordinates = " → ".join(f"{x:.2f}".replace(".", ",") for x in positions)
        return f"{group}  ·  {rate} Гц  ·  {len(positions) - 1}×    X = {coordinates}"

    def draw_rate_trace() -> None:
        if not show_rate_trace():
            rate_panel.pack_forget()
            return
        if not rate_panel.winfo_manager():
            rate_panel.pack(before=controls, anchor="w", pady=(6, 0))
        rate_title.set("Обновления за последний основной шаг · X в пикселях"
                       if ordinary_x else "Нажмите «Шаг», чтобы сравнить обновления двух групп")
        ordinary_trace.set(format_rate_trace("Обычное", hz, ordinary_x))
        fast_trace.set(format_rate_trace("Быстрое ", hz * FAST_SUBSTEPS, fast_x))

    def record_rate_update(bodies: list[Body]) -> None:
        positions = ordinary_x if bodies is arena.ordinary else fast_x
        positions.append(bodies[0].x)

    def draw() -> None:
        active_mode = mode.get()
        active_scene = scene.get()
        canvas.delete("all")
        if active_scene == "wall":
            title.set(f"Снаряд {speed:g} пикс/с — стенка {WALL_WIDTH:g} пикс.")
        else:
            title.set(SCENES[active_scene])
        canvas.create_line(10, 305, width - 10, 305, fill="#d9e6f3", width=2)
        if active_scene == "wall":
            draw_wall()
        else:
            draw_arena()
        for index, (color, label) in enumerate(((ORDINARY_COLOR, "Обычное"),
                                                (FAST_COLOR, "Быстрое"), (FIXED_COLOR, "Опора"))):
            x = 510 + index * 104
            canvas.create_rectangle(x, 18, x + 12, 30, fill=color, outline="")
            canvas.create_text(x + 18, 24, anchor="w", text=label, fill="#e5eef8",
                               font=("Segoe UI", 10))
        timing.set(f"Расчёт физики: {frame_ms:.3f} мс/кадр   "
                   f"Основных шагов: {frame_steps}   Подшагов за кадр: {frame_substeps}")
        draw_rate_trace()
        frequency = f"{hz} / {hz * FAST_SUBSTEPS} Гц" if active_mode == "multirate" else f"{hz} Гц"
        canvas.create_text(22, 24, anchor="w", fill="#e5eef8",
                           text=f"{MODE_LABELS[active_mode]}  ·  {frequency}",
                           font=("Segoe UI", 14, "bold"))

    def advance() -> None:
        if scene.get() != "wall":
            observer = None
            if show_rate_trace():
                ordinary_x[:] = [arena.ordinary[0].x]
                fast_x[:] = [arena.fast[0].x]
                observer = record_rate_update
            step_arena(arena, mode.get(), dt, observe_update=observer)
            return
        if state.y + PROJECTILE_HEIGHT >= WALL_BOTTOM:
            return

        previous_event, old_y, old_vy = state.event, state.y, state.vy
        STEP_FUNCTIONS[mode.get()](state, dt)
        if state.event.startswith("Отскок") and not previous_event:
            contact_time = state.hit_time
            if contact_time is None and state.hit_substep is not None:
                contact_time = state.hit_substep * dt / FAST_SUBSTEPS

            # Дискретная проверка фиксирует контакт в конце шага.
            contact_y = state.y
            if contact_time is not None:
                contact_y = (
                    old_y + old_vy * contact_time
                    + WALL_GRAVITY * contact_time * contact_time / 2
                )
            trail.append((WALL_X - PROJECTILE_WIDTH, contact_y))
        trail.append((state.x, state.y))

    def substeps_total() -> int:
        return state.substeps if scene.get() == "wall" else arena.substeps

    def single_step() -> None:
        nonlocal running, accumulator, frame_ms, frame_steps, frame_substeps
        running = False
        accumulator = 0.0
        previous_substeps = substeps_total()
        start = perf_counter()
        advance()
        frame_ms = (perf_counter() - start) * 1000
        frame_steps = 1
        frame_substeps = substeps_total() - previous_substeps
        draw()

    def toggle() -> None:
        nonlocal running, accumulator, last_tick
        running = not running
        accumulator = 0.0
        last_tick = perf_counter()

    def reset() -> None:
        nonlocal state, arena, pair_incoming, running, accumulator, frame_ms, frame_steps, frame_substeps
        state = State(vx=speed)
        trail[:] = [(state.x, state.y)]
        ordinary_x.clear()
        fast_x.clear()
        arena = make_scene(scene.get())
        pair_incoming = [b.vx for b in arena.fast + arena.ordinary]
        running = False
        accumulator = 0.0
        frame_ms = 0.0
        frame_steps = frame_substeps = 0
        draw()

    def restart_experiment() -> None:
        reset()
        toggle()

    def open_multirate_demo() -> None:
        mode.set("multirate")
        scene.set("mixed")
        reset()

    def tick() -> None:
        nonlocal accumulator, last_tick, running, frame_ms, frame_steps, frame_substeps
        now = perf_counter()
        if running:
            elapsed = min(now - last_tick, 0.25)
            if slow.get():
                if scene.get() == "wall":
                    elapsed *= 1 / 12
                else:
                    elapsed *= 1 / 4
            accumulator += elapsed
            if accumulator >= dt:
                previous_substeps = substeps_total()
                steps_done = 0
                wall_scene = scene.get() == "wall"
                start = perf_counter()
                while accumulator >= dt and running:
                    advance()
                    accumulator -= dt
                    steps_done += 1
                    if wall_scene:
                        landed = state.y + PROJECTILE_HEIGHT >= WALL_BOTTOM
                        left_screen = state.x < 0 or state.x > width
                        if landed or left_screen:
                            running = False
                    elif scene.get() in PAIR_SCENES:
                        time_limit_reached = arena.steps >= hz * 2
                        body_left_view = any(
                            body.x < 42 or body.x + body.w > width - 48
                            for body in arena.fast + arena.ordinary
                        )
                        if time_limit_reached or body_left_view:
                            running = False
                frame_ms = (perf_counter() - start) * 1000
                frame_steps = steps_done
                frame_substeps = substeps_total() - previous_substeps
                draw()
        last_tick = now
        root.after(8, tick)

    for value, label in MODE_LABELS.items():
        if value == "ccd":
            label = "Continuous Collision Detection (CCD)"
        ttk.Radiobutton(modes, text=label, value=value,
                        variable=mode, command=restart_experiment).pack(side="left", padx=(0, 14))
    ttk.Checkbutton(modes, text="Замедленный показ", variable=slow).pack(side="left")
    scene_options = {
        "4": ("wall", "Стенка"), "5": ("stack", "Стек"), "6": ("arena", "Общая"),
        "7": ("mixed", "Пара"), "8": ("supports", "Опоры"),
        "9": ("ordinary", "Два обычных"), "0": ("fast", "Два быстрых"),
    }
    ttk.Label(scenes, text="Основные").grid(row=0, column=0, sticky="w", padx=(0, 12))
    ttk.Label(scenes, text="Дополнительные").grid(row=1, column=0, sticky="w", padx=(0, 12))
    for index, (number, (value, label)) in enumerate(scene_options.items()):
        row, column = (0, index + 1) if index < 3 else (1, index - 2)
        ttk.Radiobutton(scenes, text=f"{number}  {label}", value=value,
                        variable=scene, command=restart_experiment).grid(
                            row=row, column=column, sticky="w", padx=(0, 14))
    ttk.Button(controls, text="Шаг", command=single_step).pack(side="left")
    ttk.Button(controls, text="Пуск / пауза", command=toggle).pack(side="left", padx=8)
    ttk.Button(controls, text="Сброс", command=reset).pack(side="left")
    ttk.Button(controls, text="Показать Multi-rate", command=open_multirate_demo).pack(side="left", padx=(8, 0))

    draw()
    tick()
    root.mainloop()
