from math import ceil

from gmdbuilder import Level
from touhou_scs.utils import init_level, unknown_g

if __name__ != "__main__":
    print("Don't import this! exiting.")
    exit()

level = Level.from_live_editor()
# level.export_to_file("touhou scs.gdlvl")
# level.export_to_live_editor()
init_level(level)

from touhou_scs import enums as e
from touhou_scs import lib
from touhou_scs.component import BulletAlloc, Component
from touhou_scs.lib import Stage, rgb, save_all, yinyang
from touhou_scs.misc import add_disable_all_prefabs, add_enemy_collisions, add_pickup_collisions, add_plr_collisions


main = (Component("Main", 36, 7)
    .assert_spawn_order(False)
    .Spawn(0, lib.Stage.stage1.caller, True)
)

c1 = lib.circle1

# ===========================================================================
# POSITIONING POINTERS
# ===========================================================================

top_left = lib.pointer.next()
top_right = lib.pointer.next()
middle_test = lib.pointer.next()
middle_left = lib.pointer.next()
middle_right = lib.pointer.next()
side_left = lib.pointer.next()
side_right = lib.pointer.next()

pos_setup = (Component("Position Setup", unknown_g(), 11)
    .assert_spawn_order(True)
    .set_context(target=top_left)
        .SetPosition(0, x=0,   y=420)
    .set_context(target=top_right)
        .SetPosition(0, x=360, y=420)
    .set_context(target=middle_test)
        .SetPosition(0, x=180, y=300)
    .set_context(target=middle_left)
        .SetPosition(0, x=90, y=280)
    .set_context(target=middle_right)
        .SetPosition(0, x=180+90, y=280)
    .set_context(target=side_left)
        .SetPosition(0, x=60, y=260)
    .set_context(target=side_right)
        .SetPosition(0, x=360-60, y=260)
    .clear_context()
)

# ===========================================================================
# BULLET COMPONENTS
# ===========================================================================

test_bullet = (Component("TestBullet", unknown_g(), 5)
    .assert_spawn_order(True)
    .set_context(target=e.EMPTY_BULLET)
        .GotoGroup(0, e.EMPTY_EMITTER)
        .Toggle(e.TICK, True)
        .Pulse(0, rgb(255,0,0), t=4.5)
        .Alpha(0, t=0, opacity=0)
        .Alpha(e.TICK, t=0.3, opacity=100)
        .Scale(0, factor=2, t=0.4, reverse=True)
        .PointToGroup(e.TICK, e.EMPTY_TARGET_GROUP)
        .MoveTowards(e.TICK, e.EMPTY_TARGET_GROUP, t=4.5, dist=450, type=e.Easing.EASE_IN, rate=1.4)
        .Pulse(0.2, rgb(255,105,5), fadeIn=0.1, t=0, fadeOut=0.2)
    .set_context(target=e.EMPTY_COLLISION)
        .Toggle(-e.TICK, False)
        .Toggle(1, True)
    .clear_context()
)

test_bullet3 = (Component("TestBullet", unknown_g(), 5)
    .assert_spawn_order(True)
    .set_context(target=e.EMPTY_BULLET)
        .GotoGroup(0, e.EMPTY_EMITTER)
        .Toggle(e.TICK, True)
        .Pulse(0, rgb(105,0,205), t=5)
        .Alpha(0, t=0, opacity=0)
        .Alpha(e.TICK, t=0.6, opacity=100)
        .Scale(0, factor=2, t=0.4, reverse=True)
        .PointToGroup(e.TICK, e.EMPTY_TARGET_GROUP)
        .MoveTowards(e.TICK, e.EMPTY_TARGET_GROUP, t=4, dist=450, type=e.Easing.EASE_IN, rate=1.6)
    .set_context(target=e.EMPTY_COLLISION)
        .Toggle(-e.TICK, False)
        .Toggle(1, True)
    .clear_context()
)


test_bullet4 = (Component("TestBullet", unknown_g(), 5)
    .assert_spawn_order(True)
    .set_context(target=e.EMPTY_BULLET)
        .GotoGroup(0, e.EMPTY_EMITTER)
        .Toggle(e.TICK, True)
        .Pulse(0, rgb(0,50,255), t=5)
        .Alpha(0, t=0, opacity=0)
        .Alpha(e.TICK, t=0.6, opacity=100)
        .Scale(0, factor=2, t=0.4, reverse=True)
        .PointToGroup(e.TICK, e.EMPTY_TARGET_GROUP)
        .MoveTowards(e.TICK, e.EMPTY_TARGET_GROUP, t=3, dist=450, type=e.Easing.EASE_IN, rate=1.6)
    .set_context(target=e.EMPTY_COLLISION)
        .Toggle(-e.TICK, False)
        .Toggle(1, True)
    .clear_context()
)


test_bullet2 = (Component("TestBullet", unknown_g(), 5)
    .assert_spawn_order(True)
    .set_context(target=e.EMPTY_BULLET)
        .GotoGroup(0, e.EMPTY_EMITTER)
        .Toggle(e.TICK, True)
        .Pulse(0, rgb(50, 70, 230), t=4.1)
        .Alpha(0, t=0, opacity=0)
        .Alpha(e.TICK, t=0.3, opacity=100)
        .Scale(0, factor=1.7, t=0.4, hold=2)
        .PointToGroup(e.TICK, e.EMPTY_TARGET_GROUP)
        .MoveTowards(e.TICK, e.EMPTY_TARGET_GROUP, t=2, dist=450, type=e.Easing.EASE_IN, rate=1.6)
        .Pulse(2, rgb(205,90,250), fadeIn=0.1, t=0, fadeOut=0.4)
    .set_context(target=e.EMPTY_COLLISION)
        .Toggle(-e.TICK, False)
        .Toggle(1, True)
    .clear_context()
)

# ===========================================================================
# TEST PATTERNS
# ===========================================================================

RED_START = 1.0
PURPLE_START = RED_START + 3
BLUE_START = PURPLE_START + 3
FIXED_START = BLUE_START + 15
FIRING_END = FIXED_START + 10

BulletAlloc.start()

test_enemy_g, _g2 = yinyang.next()
test_enemy = (Component("TestEnemy", unknown_g(), 5)
    .assert_spawn_order(True)
    .set_context(target=test_enemy_g)
        .GotoGroup(0, middle_test)
    .clear_context()
    .pointer.SetPointerCircle(0.4, location=test_enemy_g, follow=True)
)

# Each emitter can roll on the same tick as another, so give it two scratch timers.
wave_timers = iter(range(60, 80, 2))

def add_waves(time: float, bullet_comp: Component, bullet_pool: lib.BulletPool, *,
    interval: float, num_bullets: int,
    orbit_pivot: int | None = None, orbit_dx: float = 0):
    """Fire until FIRING_END, rerolling the direction and optional orbit each wave."""
    waves = ceil((FIRING_END - time) / interval)
    pc = test_enemy.pointer.pc
    orbit_timer = next(wave_timers)
    with test_enemy.temp_context(target=pc.all):
        if orbit_pivot is not None:
            test_enemy.MoveBy(time - 8 * e.TICK, dx=orbit_dx, dy=0, t=0)
        for wave in range(waves):
            fire_time = time + wave * interval
            # Give the orbit time to move the center before using it as a pivot.
            if orbit_pivot is not None:
                test_enemy.random.Rotate(fire_time - 6 * e.TICK,
                    spread=180, center=orbit_pivot, timer=orbit_timer)
            test_enemy.random.Rotate(fire_time - 2 * e.TICK,
                spread=180, center=pc.center, timer=orbit_timer + 1)
    test_enemy.timed.RadialWave(time, bullet_comp, bullet_pool,
        waves=waves, interval=interval, numBullets=num_bullets,
    )
    test_enemy.pointer.CleanPointerCircle()


add_waves(RED_START, test_bullet, lib.bullet3, interval=0.5, num_bullets=30,
    orbit_pivot=test_enemy_g, orbit_dx=40)

test_enemy.pointer.SetPointerCircle(PURPLE_START, location=middle_left, follow=True)
add_waves(PURPLE_START + 0.5, test_bullet3, lib.bullet3, interval=1, num_bullets=14,
    orbit_pivot=middle_left, orbit_dx=-60)

test_enemy.pointer.SetPointerCircle(PURPLE_START - 0.5, location=middle_right, follow=True)
add_waves(PURPLE_START, test_bullet3, lib.bullet3, interval=1, num_bullets=14,
    orbit_pivot=middle_right, orbit_dx=-60)

test_enemy.pointer.SetPointerCircle(BLUE_START - 0.5, location=side_left, follow=True)
add_waves(BLUE_START, test_bullet4, lib.bullet3, interval=1.8, num_bullets=40,
    orbit_pivot=side_left, orbit_dx=-20)

test_enemy.pointer.SetPointerCircle(BLUE_START - 0.3, location=side_right, follow=True)
add_waves(BLUE_START + 0.2, test_bullet4, lib.bullet3, interval=1.8, num_bullets=40,
    orbit_pivot=side_right, orbit_dx=-20)

# Phase 4 keeps the lanes fixed across all waves.
fixed_interval = 0.25
(test_enemy
    .pointer.SetPointerCircle(FIXED_START - 1, location=test_enemy_g, follow=True)
    .set_context(target=test_enemy.pointer.pc.all)
        .Rotate(FIXED_START - 0.5, center=test_enemy_g, angle=11.25, t=0)
    .clear_context()
    .timed.RadialWave(FIXED_START, test_bullet2, lib.bullet2,
        waves=ceil((FIRING_END - FIXED_START) / fixed_interval), interval=fixed_interval, numBullets=16)
    .pointer.CleanPointerCircle()
)


yinyang.spawn_enemy(Stage.stage1, 1.0, test_enemy, 3000, (test_enemy_g,))

Stage.stage1.Spawn(0, pos_setup.caller, True)


add_enemy_collisions()
add_disable_all_prefabs()
add_plr_collisions()
add_pickup_collisions()

BulletAlloc.resolve()

save_all(level=level, live_editor=True)
