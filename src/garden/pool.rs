//! A few worker threads made once with the garden, that run each of the frame's shared jobs
//! across all of them and the calling thread together. A job borrows the frame: `run` returns
//! only once every worker has finished it. No thread is spawned and nothing is allocated per
//! job, so a frame's threads cost neither spawn jitter nor allocations.
//!
//! Between jobs a worker, and the caller waiting on them, spin for a moment before they sleep:
//! a frame's jobs come close together, and a thread woken from sleep can take longer to come
//! back than a small job takes to do.

use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// How long a worker waits awake for the next job, and the caller for the workers, before
/// sleeping.
const SPIN: Duration = Duration::from_micros(500);

/// Spins until `ready()` or SPIN has passed: whether it was ready.
fn spin_for(ready: impl Fn() -> bool) -> bool {
    let start = Instant::now();
    loop {
        for _ in 0..64 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
        if start.elapsed() >= SPIN {
            return ready();
        }
    }
}

/// A job's work, called once with each share's index.
type Work<'a> = dyn Fn(usize) + Sync + 'a;

/// The job being run, its lifetime erased so the workers can hold it; see `Pool::run`.
#[derive(Clone, Copy)]
struct Job(*const Work<'static>);

// SAFETY: the pointer is only dereferenced while `run` holds the borrow it came from, and the
// work it points at is `Sync`.
unsafe impl Send for Job {}

#[derive(Default)]
struct State {
    job: Option<Job>,
    /// Counts the jobs handed out, so a worker knows a new one from the one it finished.
    round: u64,
    /// Workers still on this round's job.
    left: usize,
    panicked: bool,
    quit: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    done: Condvar,
    /// The state's round and workers left, as the spinning read them without the lock.
    posted: AtomicU64,
    left: AtomicUsize,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // A worker's panic is caught outside the lock, so the lock is never poisoned by one.
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// The garden's worker threads.
pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    /// A pool that runs each job in `shares` shares at once: on `shares - 1` workers and the
    /// calling thread. One share spawns no thread.
    pub fn new(shares: usize) -> Self {
        let shared = Arc::new(Shared::default());
        let workers = (1..shares.max(1))
            .map(|index| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("garden-{index}"))
                    .spawn(move || work(&shared, index))
                    .expect("spawn a garden worker")
            })
            .collect();
        Self { shared, workers }
    }

    /// How many shares each job runs in.
    pub fn shares(&self) -> usize {
        self.workers.len() + 1
    }

    /// Runs `work(share)` for every share `0..shares()` at once, share 0 on this thread, and
    /// returns once all are done. A panic in any share is raised here, after all are done.
    pub fn run(&self, work: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            work(0);
            return;
        }
        // SAFETY: the job's lifetime is erased so the workers can take it from the shared
        // state. It is not used past this call: every worker has finished with it, and it is
        // cleared, before this function returns or unwinds, since a panic in share 0 is
        // caught and held until the workers are done.
        let job = Job(unsafe {
            std::mem::transmute::<*const Work<'_>, *const Work<'static>>(work as *const Work<'_>)
        });
        {
            let mut state = self.shared.lock();
            state.job = Some(job);
            state.round = state.round.wrapping_add(1);
            state.left = self.workers.len();
            state.panicked = false;
            self.shared.left.store(state.left, Ordering::Release);
            self.shared.posted.store(state.round, Ordering::Release);
        }
        self.shared.wake.notify_all();
        let mine = catch_unwind(AssertUnwindSafe(|| work(0)));
        spin_for(|| self.shared.left.load(Ordering::Acquire) == 0);
        let mut state = self.shared.lock();
        while state.left > 0 {
            state = self
                .shared
                .done
                .wait(state)
                .unwrap_or_else(|p| p.into_inner());
        }
        state.job = None;
        let theirs = state.panicked;
        drop(state);
        if let Err(why) = mine {
            resume_unwind(why);
        }
        assert!(!theirs, "a garden worker panicked");
    }
}

/// A worker's life: each new job once, until the pool goes.
fn work(shared: &Shared, index: usize) {
    let mut seen = 0u64;
    loop {
        let job = {
            spin_for(|| shared.posted.load(Ordering::Acquire) != seen);
            let mut state = shared.lock();
            while state.round == seen && !state.quit {
                state = shared.wake.wait(state).unwrap_or_else(|p| p.into_inner());
            }
            if state.quit {
                return;
            }
            seen = state.round;
            state.job
        };
        let ok = job.is_none_or(|Job(work)| {
            // SAFETY: `run` keeps the job alive until this worker has counted itself done.
            catch_unwind(AssertUnwindSafe(|| unsafe { (*work)(index) })).is_ok()
        });
        let mut state = shared.lock();
        state.panicked |= !ok;
        state.left -= 1;
        shared.left.store(state.left, Ordering::Release);
        if state.left == 0 {
            shared.done.notify_one();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.lock().quit = true;
        self.shared.wake.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_share_runs_once_a_job_and_borrows_the_callers_data() {
        for shares in 1..=4 {
            let pool = Pool::new(shares);
            assert_eq!(pool.shares(), shares);
            for round in 0..200usize {
                let mut slots = vec![0usize; shares];
                let cells: Vec<Mutex<&mut usize>> = slots.iter_mut().map(Mutex::new).collect();
                let calls = AtomicUsize::new(0);
                pool.run(&|share| {
                    **cells[share].lock().unwrap() += share + round;
                    calls.fetch_add(1, Ordering::Relaxed);
                });
                drop(cells);
                assert_eq!(calls.into_inner(), shares, "{shares} shares, round {round}");
                let want: Vec<usize> = (0..shares).map(|s| s + round).collect();
                assert_eq!(slots, want, "{shares} shares, round {round}");
            }
        }
    }

    #[test]
    fn a_workers_panic_reaches_the_caller_and_the_pool_runs_on() {
        let pool = Pool::new(3);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&|share| assert_ne!(share, 2, "share 2 fails"));
        }));
        assert!(caught.is_err(), "the worker's panic was lost");
        let calls = AtomicUsize::new(0);
        pool.run(&|_| {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.into_inner(), 3);
    }

    #[test]
    fn the_callers_panic_waits_for_the_workers() {
        let pool = Pool::new(2);
        let finished = AtomicUsize::new(0);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&|share| {
                if share == 0 {
                    panic!("share 0 fails");
                }
                thread::sleep(std::time::Duration::from_millis(30));
                finished.fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(caught.is_err());
        // The worker had finished before the caller's panic was raised.
        assert_eq!(finished.load(Ordering::Relaxed), 1);
    }
}
