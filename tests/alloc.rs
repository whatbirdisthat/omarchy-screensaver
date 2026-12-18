//! Steady-state skyfall frames allocate nothing on one thread. With more threads, only the
//! scope's thread spawns allocate, a constant per frame.
//!
//! Only the measuring thread's allocations count (spawns are allocated on the spawning
//! thread): the test harness's own thread allocates when it prints its "has been running for
//! over 60 seconds" warning, which a loaded machine reached, and that is not the scene's.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::atomic::{AtomicU64, Ordering},
};

use omarchy_launch_screensaver::skyfall::{Scene, meteors::Kind};

struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Whether this thread's allocations are being counted.
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

/// Counts an allocation if this thread is the one measuring. A const thread-local with no
/// destructor allocates nothing to read; during thread teardown it reads as not counting.
fn count() {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations_per_frame(threads: usize, meteors: bool) -> f64 {
    let (width, height) = (640, 360);
    let mut scene = Scene::new(1);
    scene.set_threads(threads);
    let mut canvas = vec![0u8; width * height * 4];
    // The first frames at a size make its buffers.
    for _ in 0..4 {
        scene.step(1.0 / 60.0);
        scene
            .render(&mut canvas, width as i32, height as i32, 1)
            .unwrap();
    }
    // Every kind of meteor spawns and strikes within the measured frames, and their debris,
    // dust, splash, steam and rings live through the rest.
    let frames = if meteors {
        let now = scene.time();
        let kinds = [
            Kind::BurnUp,
            Kind::Airburst,
            Kind::Mountain,
            Kind::Prairie,
            Kind::Ocean,
        ];
        for (i, kind) in kinds.into_iter().enumerate() {
            scene.inject(kind, None, now + 1.8 + 0.2 * i as f64);
        }
        // Eight seconds: the ocean splash's crown, its tearing and its jet at their peak.
        480
    } else {
        30
    };
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    COUNTING.with(|c| c.set(true));
    for _ in 0..frames {
        scene.step(1.0 / 60.0);
        scene
            .render(&mut canvas, width as i32, height as i32, 1)
            .unwrap();
    }
    COUNTING.with(|c| c.set(false));
    (ALLOCATIONS.load(Ordering::Relaxed) - before) as f64 / f64::from(frames)
}

#[test]
fn steady_frames_allocate_nothing_but_thread_spawns() {
    // One test, so no other test's allocations land in the count.
    assert_eq!(allocations_per_frame(1, false), 0.0, "one thread allocated");
    assert_eq!(
        allocations_per_frame(1, true),
        0.0,
        "one thread allocated with meteors"
    );
    let threaded = allocations_per_frame(4, false);
    // Positive control: spawning three scoped threads does allocate, so the counter works.
    assert!(threaded > 0.0, "the counter saw no thread spawns");
    // A constant per frame, from the spawns alone: a few per spawned thread.
    assert!(
        threaded <= 16.0,
        "{threaded} allocations per frame on four threads"
    );
}
