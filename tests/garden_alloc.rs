//! Steady-state walled-garden frames allocate nothing, on one thread or four: sky, land, stones,
//! ash, glass plants, floating lights, the cracks or a circuit board, the fog, bloom and light
//! shafts, lines and the clock, by day, at dusk and by night. Its own test binary, so no other
//! test's allocations land in the count.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicU64, Ordering},
};

use omarchy_launch_screensaver::{
    garden::{Garden, circuit::Floor},
    options::Options,
};

struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations(
    garden: &mut Garden,
    canvas: &mut [u8],
    (width, height): (i32, i32),
    frames: u32,
) -> u64 {
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for _ in 0..frames {
        // A tenth of a second a frame, so the camera moves through the clearing.
        garden.step(0.1);
        garden.render(canvas, width, height, 1).unwrap();
    }
    ALLOCATIONS.load(Ordering::Relaxed) - before
}

#[test]
fn steady_garden_frames_allocate_nothing() {
    let options = Options {
        headless: true,
        seed: Some(1),
        ..Options::default()
    };
    let mut garden = Garden::new(&options);
    // One thread first, then four.
    garden.set_threads(1);
    let size = (320, 180);
    let mut canvas = vec![0u8; 320 * 180 * 4];
    // 2026-12-18 13:00 and 03:00 AEDT, then a moonlit night.
    garden.pin_time(1_797_559_200.0);
    // The first frame at a size makes its buffers.
    let first = allocations(&mut garden, &mut canvas, size, 1);
    // Positive control: that first frame did allocate, so the counter sees the garden's work.
    assert!(
        first > 0,
        "the counter saw no allocation on the first frame"
    );
    assert_eq!(allocations(&mut garden, &mut canvas, size, 60), 0, "by day");
    garden.pin_time(1_797_523_200.0);
    // By day no floating lights; at night they rise, puff and wander, from a fixed pool.
    assert_eq!(garden.lights_aloft(), 0, "lights by day");
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "by night"
    );
    // Positive control: the night frames counted moved and drew the floating lights.
    let aloft = garden.lights_aloft();
    assert!(aloft >= 10, "only {aloft} lights aloft");
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "by night, the lights aloft"
    );
    // The creatures among the lights, every event in turn: a swarm, a crossing, a cascade and
    // the spores, 13 + 3 + 7 + 3 + 10 + 3 + 14 seconds of frames.
    garden.showcase();
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 560),
        0,
        "by night, the creatures and their events"
    );
    // Positive control: those frames moved and drew the creatures, through every event.
    let (out, begun) = garden.creatures();
    assert!(out >= 20, "only {out} creatures out");
    assert_eq!(begun, 4, "{begun} events begun");
    // Rain on the glass: the beads, the wet rims, the creatures in shelter.
    garden.force_rain(3.0);
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 120),
        0,
        "by night, in the rain"
    );
    // Positive control: the glass those frames drew was wet.
    assert!(garden.wetness() > 0.5, "wetness {}", garden.wetness());
    garden.force_rain(0.0);
    // 2027-01-22 23:30 AEDT: a full moon up, its halo and its light on the land.
    garden.pin_time(1800621000.0);
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "under a full moon"
    );
    // Positive control: those frames drew the fog and gathered the bloom.
    let (veil, glow) = garden.atmosphere();
    assert!(veil > 0.0 && glow > 0.0, "fog {veil}, bloom {glow}");
    // Looking up through the gap: the whole frame sky, stars, figures and the moon.
    garden.look(55.0, 71.0, 1.0e6);
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "looking up"
    );
    // At dusk, with the glass plants close and glowing: on until the eye is among them.
    garden.look(0.0, 0.0, 0.0);
    garden.pin_time(1_797_587_400.0);
    for _ in 0..200 {
        if garden.glass_in_view() >= 120 {
            break;
        }
        garden.step(7.0);
        garden.render(&mut canvas, size.0, size.1, 1).unwrap();
    }
    // Positive control: the frames counted draw the glass.
    let near = garden.glass_in_view();
    assert!(near >= 120, "only {near} glass segments in view");
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "among the glass at dusk"
    );
    // Each circuit board in turn, by night: its pieces kept between frames, from a list made
    // once at its full size.
    garden.pin_time(1_797_523_200.0);
    for floor in &Floor::ALL[1..] {
        garden.set_ground(*floor);
        allocations(&mut garden, &mut canvas, size, 1);
        assert_eq!(
            allocations(&mut garden, &mut canvas, size, 60),
            0,
            "by night, the {} board",
            floor.name()
        );
        // Positive control: those frames drew the board.
        let seen = garden.board_in_view();
        assert!(
            seen >= 10,
            "only {seen} pieces of the {} board",
            floor.name()
        );
    }
    garden.set_ground(Floor::Cracks);
    // On four threads: the pool was made with them, so a frame spawns nothing.
    garden.set_threads(4);
    garden.pin_time(1_797_559_200.0);
    // Each worker's first job sets up its thread once.
    let warm = allocations(&mut garden, &mut canvas, size, 1);
    assert!(warm <= 3, "the workers' first frame allocated {warm} times");
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "on four threads, by day"
    );
    garden.pin_time(1800621000.0);
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "on four threads, under a full moon"
    );
    garden.pin_time(1_797_587_400.0);
    assert_eq!(
        allocations(&mut garden, &mut canvas, size, 60),
        0,
        "on four threads, among the glass at dusk"
    );
    assert!(garden.glass_in_view() > 0);
}
