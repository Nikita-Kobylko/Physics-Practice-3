"""Параметры физики, начальные условия сцен и алгоритмы столкновений."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations, product
from math import inf


# Начальная скорость снаряда, частота физики и коэффициент восстановления.
START_SPEED = 2000.0
PHYSICS_HZ = 60
RESTITUTION = 1.0

# Геометрия и ускорение в сцене со стенкой.
START_X = 110.0
PROJECTILE_WIDTH = 6.0
PROJECTILE_HEIGHT = 14.0
PROJECTILE_Y = 184.0
WALL_X = 420.0
WALL_WIDTH = 10.0
WALL_TOP = 100.0
WALL_BOTTOM = 304.0
WALL_GRAVITY = 2000.0

FAST_SUBSTEPS = 4
GRAVITY = 480.0
FAST_RESTITUTION = 0.35
SOLVER_PASSES = 16
ARENA_WIDTH, ARENA_HEIGHT = 840, 318


SCENES = {
    "wall": "Снаряд и стенка",
    "supports": "Столбики и падающие тела",
    "mixed": "Быстрое и обычное",
    "ordinary": "Два обычных",
    "fast": "Два быстрых",
    "stack": "Падение и стопка",
    "arena": "Общая сцена",
}
PAIR_SCENES = {"mixed", "ordinary", "fast"}


@dataclass(frozen=True)
class AABB:
    left: float
    top: float
    right: float
    bottom: float


WALL = AABB(WALL_X, WALL_TOP, WALL_X + WALL_WIDTH, WALL_BOTTOM)


@dataclass
class State:
    x: float = START_X
    vx: float = START_SPEED
    steps: int = 0
    event: str = ""
    hit_time: float | None = None
    substeps: int = 0
    hit_substep: int | None = None
    y: float = PROJECTILE_Y
    vy: float = 0.0

    contact_y: float | None = None

    def fall(self, dt: float) -> None:
        self.y += self.vy * dt + WALL_GRAVITY * dt * dt / 2
        self.vy += WALL_GRAVITY * dt
        if self.y + PROJECTILE_HEIGHT >= WALL_BOTTOM:
            self.y = WALL_BOTTOM - PROJECTILE_HEIGHT
            self.vy = 0.0


def advance_discrete(state: State, dt: float) -> bool:
    """Переместить снаряд и вернуть True, если пересечение в конце шага привело к отскоку."""
    state.fall(dt)
    old_x = state.x
    state.x += state.vx * dt
    projectile_right = state.x + PROJECTILE_WIDTH
    wall_right = WALL_X + WALL_WIDTH
    vertical_overlap = (
        state.y < WALL_BOTTOM
        and state.y + PROJECTILE_HEIGHT > WALL_TOP
    )
    horizontal_overlap = state.x < wall_right and projectile_right > WALL_X

    if not vertical_overlap:
        return False

    started_left = old_x + PROJECTILE_WIDTH <= WALL_X
    started_right = old_x >= wall_right
    if horizontal_overlap:
        if started_left and state.vx > 0:
            state.x = WALL_X - PROJECTILE_WIDTH
        elif started_right and state.vx < 0:
            state.x = wall_right
        else:
            return False

        state.vx *= -RESTITUTION
        state.contact_y = state.y + PROJECTILE_HEIGHT / 2
        state.event = "Отскок"
        return True

    if started_left and state.x >= wall_right:
        # Туннелирование фиксируется как событие. Положение и скорость сохраняются.
        state.event = "Туннелирование"

    return False


def step_discrete(state: State, dt: float) -> None:
    advance_discrete(state, dt)
    state.steps += 1


def step_multirate(state: State, dt: float) -> None:
    """Выполнить один основной шаг с подшагами снаряда в сцене со стенкой."""
    fast_dt = dt / FAST_SUBSTEPS
    for index in range(1, FAST_SUBSTEPS + 1):
        if advance_discrete(state, fast_dt):
            state.hit_substep = index
        state.substeps += 1
    state.steps += 1


def axis_times(
    moving_min: float,
    moving_max: float,
    target_min: float,
    target_max: float,
    speed: float,
) -> tuple[float, float]:
    """Найти интервал времени, когда проекции пересекаются по одной оси."""
    if speed == 0:
        # Без относительного движения проекции либо всегда пересекаются, либо никогда.
        overlaps = moving_min < target_max and moving_max > target_min
        if overlaps:
            return -inf, inf
        return inf, -inf

    first_edge_time = (target_min - moving_max) / speed
    second_edge_time = (target_max - moving_min) / speed
    entry_time = min(first_edge_time, second_edge_time)
    exit_time = max(first_edge_time, second_edge_time)
    return entry_time, exit_time


def swept_aabb(
    moving: AABB, target: AABB, vx: float, vy: float, dt: float
) -> tuple[float, str] | None:
    """Найти время первого касания и ось нормали для двух раздельных прямоугольников.

    Скорость задана относительно второго прямоугольника. Если тела уже
    пересекаются в начале шага, сначала нужно скорректировать их положения.
    """
    x_enter, x_exit = axis_times(moving.left, moving.right, target.left, target.right, vx)
    y_enter, y_exit = axis_times(moving.top, moving.bottom, target.top, target.bottom, vy)
    # Пересечение по обеим осям начинается с более позднего входа.
    contact_time = max(x_enter, y_enter)
    exit_time = min(x_exit, y_exit)
    within_step = 0 <= contact_time <= dt
    has_overlap = contact_time < exit_time
    if not within_step or not has_overlap:
        return None

    if x_enter >= y_enter:
        return contact_time, "x"
    return contact_time, "y"


def step_ccd(state: State, dt: float) -> None:
    """Рассчитать шаг снаряда с учётом возможного касания стенки внутри шага."""
    old_y, old_vy = state.y, state.vy
    state.fall(dt)
    projectile = AABB(
        state.x, state.y, state.x + PROJECTILE_WIDTH, state.y + PROJECTILE_HEIGHT
    )
    # Высота для проверки уже обновлена, поиск контакта со стенкой идёт вдоль X.
    contact = swept_aabb(projectile, WALL, state.vx, 0.0, dt)
    remaining_time = dt
    if contact is not None:
        hit_time, _axis = contact
        if state.vx > 0:
            state.x = WALL.left - PROJECTILE_WIDTH
        else:
            state.x = WALL.right

        state.vx *= -RESTITUTION
        remaining_time -= hit_time
        state.event = "Отскок CCD"
        state.hit_time = hit_time
        state.contact_y = (
            old_y + old_vy * hit_time
            + WALL_GRAVITY * hit_time**2 / 2
            + PROJECTILE_HEIGHT / 2
        )

    state.x += state.vx * remaining_time
    state.steps += 1


STEP_FUNCTIONS = {
    "discrete": step_discrete,
    "multirate": step_multirate,
    "ccd": step_ccd,
}


@dataclass
class Body:
    x: float
    y: float
    w: float
    h: float
    inverse_mass: float
    vx: float = 0.0
    vy: float = 0.0
    fast: bool = False

    def bounds(self) -> AABB:
        return AABB(self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass
class Arena:
    fixed: list[Body]
    ordinary: list[Body]
    fast: list[Body]
    steps: int = 0
    substeps: int = 0
    mixed_hits: int = 0
    gravity: float = GRAVITY


def make_arena() -> Arena:
    fixed = [Body(x, y, 36, 36, 0) for x in (215, 395, 575) for y in (232, 268)]
    ordinary = [Body(190 + 37 * col, 90 + 48 * row + (col % 3) * 4, 18, 18, 1)
                for row in range(2) for col in range(10)]
    fast = [Body(124 + 8 * i, 109 + 34 * i, 9, 9, 2, vx=660 - 60 * i, fast=True)
            for i in range(3)]
    return Arena(fixed, ordinary, fast)


def make_scene(scene: str) -> Arena:
    if scene in PAIR_SCENES:
        a = Body(238, 104, 24, 24, 1, vx=270)
        b = Body(492, 104, 24, 24, 1, vx=-270)
        if scene in {"mixed", "fast"}:
            a.fast, a.inverse_mass, a.vx = True, 3, 620
            a.w = a.h = 14
        if scene == "mixed":
            b.vx = -110
        elif scene == "fast":
            b.x = 482
            b.fast, b.inverse_mass, b.vx = True, 3, -560
            b.w = b.h = 14
        ordinary = [body for body in (a, b) if not body.fast]
        fast = [body for body in (a, b) if body.fast]
        return Arena([], ordinary, fast)
    if scene == "stack":
        blocks = [Body(387 + col * 22, 218 - row * 36, 22, 22, 1)
                  for col in range(3) for row in range(5)]
        return Arena([Body(337, 268, 166, 36, 0)], blocks, [])
    if scene == "supports":
        fixed = [Body(205 + i * 94, 268, 36, 36, 0) for i in range(5)]
        blocks = [Body(base.x + 7, 246 - row * 76, 22, 22, 1)
                  for base in fixed for row in range(3)]
        return Arena(fixed, blocks, [])
    return make_arena()


GROUND = Body(0, 304, ARENA_WIDTH, 14, 0)


def move_bodies(bodies: list[Body], dt: float) -> None:
    for body in bodies:
        body.x += body.vx * dt
        body.y += body.vy * dt


def apply_impulse(arena: Arena, a: Body, b: Body, nx: int, ny: int) -> None:
    """Изменить скорости тел импульсом вдоль нормали, направленной от b к a."""
    relative_vx = a.vx - b.vx
    relative_vy = a.vy - b.vy
    normal_speed = relative_vx * nx + relative_vy * ny
    # Отрицательная скорость по нормали означает, что тела сближаются.
    if normal_speed >= -1e-9:
        return

    fast_body_involved = a.fast or b.fast
    both_can_move = a.inverse_mass != 0 and b.inverse_mass != 0
    horizontal_impact = nx != 0 and both_can_move
    restitution = 0.0
    if normal_speed < -50 and (fast_body_involved or horizontal_impact):
        restitution = FAST_RESTITUTION

    inverse_mass_sum = a.inverse_mass + b.inverse_mass
    impulse = -(1 + restitution) * normal_speed / inverse_mass_sum
    a.vx += impulse * a.inverse_mass * nx
    a.vy += impulse * a.inverse_mass * ny
    b.vx -= impulse * b.inverse_mass * nx
    b.vy -= impulse * b.inverse_mass * ny
    if a.fast != b.fast and a.inverse_mass > 0 and b.inverse_mass > 0:
        arena.mixed_hits += 1


def resolve_overlaps(
    arena: Arena, pairs: list[tuple[Body, Body]], hold_ordinary: bool = False
) -> None:
    for _ in range(SOLVER_PASSES):
        corrected = False
        for a, b in pairs:
            left = a.x + a.w - b.x
            right = b.x + b.w - a.x
            top = a.y + a.h - b.y
            bottom = b.y + b.h - a.y
            depth = min(left, right, top, bottom)
            if depth <= 1e-7:
                continue
            # Коррекция положения выполняется по оси наименьшего перекрытия.
            if depth == left:
                nx, ny = -1, 0
            elif depth == right:
                nx, ny = 1, 0
            elif depth == top:
                nx, ny = 0, -1
            else:
                nx, ny = 0, 1

            inverse_b = b.inverse_mass
            if hold_ordinary and not b.fast:
                # На подшаге быстрых тел положение обычного тела фиксировано.
                inverse_b = 0
            correction = depth / (a.inverse_mass + inverse_b)
            a.x += correction * a.inverse_mass * nx
            a.y += correction * a.inverse_mass * ny
            b.x -= correction * inverse_b * nx
            b.y -= correction * inverse_b * ny
            apply_impulse(arena, a, b, nx, ny)
            corrected = True
        if not corrected:
            break


def advance_arena_ccd(
    arena: Arena, moving: list[Body], fast_pairs: list[tuple[Body, Body]], dt: float
) -> None:
    # CCD ищет ближайший контакт среди пар с быстрым телом.
    remaining_time = dt
    for _ in range(SOLVER_PASSES):
        earliest_hit = None
        for a, b in fast_pairs:
            relative_vx = a.vx - b.vx
            relative_vy = a.vy - b.vy
            hit = swept_aabb(a.bounds(), b.bounds(), relative_vx, relative_vy, remaining_time)
            if hit is None:
                continue

            hit_time, axis = hit
            if earliest_hit is not None and hit_time >= earliest_hit[0]:
                continue

            # Нормаль направлена против сближения пары по оси столкновения.
            if axis == "x":
                nx = -1 if relative_vx > 0 else 1
                ny = 0
            else:
                nx = 0
                ny = -1 if relative_vy > 0 else 1
            earliest_hit = (hit_time, a, b, nx, ny)

        if earliest_hit is None:
            break

        hit_time, a, b, nx, ny = earliest_hit
        move_bodies(moving, hit_time)
        remaining_time -= hit_time
        apply_impulse(arena, a, b, nx, ny)
        if remaining_time <= 1e-9:
            return

    # Оставшееся время тела движутся с текущими скоростями.
    move_bodies(moving, remaining_time)


def step_arena(
    arena: Arena,
    mode: str,
    dt: float,
    *,
    observe_update: Callable[[list[Body]], None] | None = None,
) -> None:
    fixed_bodies = [GROUND, *arena.fixed]
    ordinary_pairs = (
        list(product(arena.ordinary, fixed_bodies))
        + list(combinations(arena.ordinary, 2))
    )
    fast_pairs = (
        list(product(arena.fast, fixed_bodies + arena.ordinary))
        + list(combinations(arena.fast, 2))
    )
    for body in arena.ordinary:
        body.vy += arena.gravity * dt

    if mode == "multirate":
        # Обычные тела обновляются один раз, быстрые — на каждом подшаге.
        move_bodies(arena.ordinary, dt)
        resolve_overlaps(arena, ordinary_pairs)
        if observe_update is not None and arena.ordinary:
            observe_update(arena.ordinary)
        fast_dt = dt / FAST_SUBSTEPS
        for _ in range(FAST_SUBSTEPS):
            for body in arena.fast:
                body.vy += arena.gravity * fast_dt
            move_bodies(arena.fast, fast_dt)
            resolve_overlaps(arena, fast_pairs, hold_ordinary=True)
            arena.substeps += 1
            if observe_update is not None and arena.fast:
                observe_update(arena.fast)
    else:
        moving = arena.ordinary + arena.fast
        for body in arena.fast:
            body.vy += arena.gravity * dt
        if mode == "ccd":
            resolve_overlaps(arena, fast_pairs)
            advance_arena_ccd(arena, moving, fast_pairs, dt)
        else:
            move_bodies(moving, dt)
        resolve_overlaps(arena, ordinary_pairs + fast_pairs)

    arena.steps += 1
