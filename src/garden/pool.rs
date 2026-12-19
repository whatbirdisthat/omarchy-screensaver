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
/// sleeping, unless `GARDEN_SPIN_US` says otherwise. Short: on a machine with no core to
/// spare, a thread spinning long keeps the compositor, or a worker it waits on, off a core.
const SPIN: Duration = Duration::from_micros(50);

/// How a thread waits awake: for how long, and whether it gives up its core to any other
/// thread that wants it as it waits, as it does unless `GARDEN_SPIN=spin` says to hold it: on
/// the iMac, yielding came out a little the better, the tail most.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Spin {
    limit: Duration,
    yields: bool,
}

impl Spin {
    /// From `GARDEN_SPIN_US` (0..=20000) and `GARDEN_SPIN`, read once as the pool is made.
    fn from_env() -> Self {
        Self::parse(
            std::env::var("GARDEN_SPIN_US").ok().as_deref(),
            std::env::var("GARDEN_SPIN").ok().as_deref(),
        )
    }

    fn parse(micros: Option<&str>, mode: Option<&str>) -> Self {
        let limit = micros
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(SPIN, |us| Duration::from_micros(us.min(20_000)));
        Self {
            limit,
            yields: mode.is_none_or(|v| v.trim() != "spin"),
        }
    }

    /// Waits awake until `ready()` or the limit has passed: whether it was ready.
    fn wait(self, ready: impl Fn() -> bool) -> bool {
        if ready() {
            return true;
        }
        if self.limit.is_zero() {
            return false;
        }
        let start = Instant::now();
        loop {
            if self.yields {
                thread::yield_now();
                if ready() {
                    return true;
                }
            } else {
                for _ in 0..64 {
                    if ready() {
                        return true;
                    }
                    std::hint::spin_loop();
                }
            }
            if start.elapsed() >= self.limit {
                return ready();
            }
        }
    }
}

/// What the pool's threads did since the stats were last taken: for finding where a slow
/// frame's time went.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Jobs run.
    pub runs: u64,
    /// Time the caller waited on workers after its own share, in all and at most in one job.
    pub wait_ns: u64,
    pub wait_max_ns: u64,
    /// Times the caller, and the workers, went to sleep for want of a job or of workers.
    pub caller_slept: u64,
    pub worker_slept: u64,
    /// The longest a worker took to start a job after it was posted.
    pub late_max_ns: u64,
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
    /// When the round was posted, in nanoseconds from `epoch`.
    posted_ns: AtomicU64,
    epoch: Option<Instant>,
    spin: Option<Spin>,
    runs: AtomicU64,
    wait_ns: AtomicU64,
    wait_max_ns: AtomicU64,
    caller_slept: AtomicU64,
    worker_slept: AtomicU64,
    late_max_ns: AtomicU64,
}

impl Shared {
    fn since_epoch(&self) -> u64 {
        self.epoch.map_or(0, |e| e.elapsed().as_nanos() as u64)
    }

    fn spin(&self) -> Spin {
        self.spin.unwrap_or(Spin {
            limit: SPIN,
            yields: false,
        })
    }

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
        let shared = Arc::new(Shared {
            epoch: Some(Instant::now()),
            spin: Some(Spin::from_env()),
            ..Shared::default()
        });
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

    /// What the threads did since this was last asked, and starts counting afresh.
    pub fn take_stats(&self) -> Stats {
        let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
        let s = &self.shared;
        Stats {
            runs: take(&s.runs),
            wait_ns: take(&s.wait_ns),
            wait_max_ns: take(&s.wait_max_ns),
            caller_slept: take(&s.caller_slept),
            worker_slept: take(&s.worker_slept),
            late_max_ns: take(&s.late_max_ns),
        }
    }

    /// Runs `work(share, chunk)` for every chunk `0..chunks`, on all the shares at once, each
    /// share taking the next chunk left whenever it finishes one: a share that starts late, or
    /// is slowed, takes fewer, and none waits idle on a band it cannot help with. The chunks
    /// must not care which share does them.
    pub fn deal(&self, chunks: usize, work: &(dyn Fn(usize, usize) + Sync)) {
        let next = AtomicUsize::new(0);
        self.run(&|share| {
            loop {
                let chunk = next.fetch_add(1, Ordering::Relaxed);
                if chunk >= chunks {
                    break;
                }
                work(share, chunk);
            }
        });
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
            self.shared
                .posted_ns
                .store(self.shared.since_epoch(), Ordering::Relaxed);
            self.shared.posted.store(state.round, Ordering::Release);
        }
        self.shared.wake.notify_all();
        let mine = catch_unwind(AssertUnwindSafe(|| work(0)));
        let waited = Instant::now();
        let awake = self
            .shared
            .spin()
            .wait(|| self.shared.left.load(Ordering::Acquire) == 0);
        let mut state = self.shared.lock();
        if !awake && state.left > 0 {
            self.shared.caller_slept.fetch_add(1, Ordering::Relaxed);
        }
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
        let waited = waited.elapsed().as_nanos() as u64;
        self.shared.runs.fetch_add(1, Ordering::Relaxed);
        self.shared.wait_ns.fetch_add(waited, Ordering::Relaxed);
        self.shared.wait_max_ns.fetch_max(waited, Ordering::Relaxed);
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
            let awake = shared
                .spin()
                .wait(|| shared.posted.load(Ordering::Acquire) != seen);
            let mut state = shared.lock();
            if !awake && state.round == seen && !state.quit {
                shared.worker_slept.fetch_add(1, Ordering::Relaxed);
            }
            while state.round == seen && !state.quit {
                state = shared.wake.wait(state).unwrap_or_else(|p| p.into_inner());
            }
            if state.quit {
                return;
            }
            seen = state.round;
            let late = shared
                .since_epoch()
                .saturating_sub(shared.posted_ns.load(Ordering::Relaxed));
            shared.late_max_ns.fetch_max(late, Ordering::Relaxed);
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

    #[test]
    fn the_spin_is_read_from_its_settings_and_bounded() {
        let spin = |us, mode| Spin::parse(us, mode);
        assert_eq!(
            spin(None, None),
            Spin {
                limit: SPIN,
                yields: true
            }
        );
        assert_eq!(spin(Some("50"), None).limit, Duration::from_micros(50));
        assert_eq!(spin(Some(" 0 "), None).limit, Duration::ZERO);
        assert_eq!(
            spin(Some("99999999"), None).limit,
            Duration::from_micros(20_000)
        );
        assert_eq!(spin(Some("soon"), None).limit, SPIN);
        assert!(spin(None, Some("yield")).yields);
        assert!(!spin(None, Some(" spin ")).yields);
    }

    #[test]
    fn a_spin_waits_until_ready_or_its_limit() {
        for yields in [false, true] {
            let none = Spin {
                limit: Duration::ZERO,
                yields,
            };
            assert!(none.wait(|| true));
            let start = Instant::now();
            assert!(!none.wait(|| false));
            let short = Spin {
                limit: Duration::from_millis(3),
                yields,
            };
            assert!(!short.wait(|| false));
            assert!(start.elapsed() >= Duration::from_millis(3));
            // Long enough that a busy machine's yields cannot use it up in six polls.
            let long = Spin {
                limit: Duration::from_secs(2),
                yields,
            };
            let calls = std::cell::Cell::new(0);
            let ready = long.wait(|| {
                calls.set(calls.get() + 1);
                calls.get() > 5
            });
            assert!(ready, "yields {yields}");
        }
    }

    #[test]
    fn the_stats_count_each_job_and_start_afresh_when_taken() {
        let pool = Pool::new(3);
        pool.take_stats();
        for _ in 0..7 {
            pool.run(&|share| {
                if share == 1 {
                    thread::sleep(Duration::from_millis(1));
                }
            });
        }
        let stats = pool.take_stats();
        assert_eq!(stats.runs, 7);
        assert!(stats.wait_max_ns >= 500_000, "{stats:?}");
        assert!(stats.wait_ns >= stats.wait_max_ns, "{stats:?}");
        assert_eq!(pool.take_stats(), Stats::default());
        assert_eq!(Pool::new(1).take_stats(), Stats::default());
    }

    #[test]
    fn a_deal_runs_every_chunk_once_on_whichever_share_is_free() {
        for shares in 1..=4 {
            let pool = Pool::new(shares);
            for chunks in [0usize, 1, 3, 17, 96] {
                let done: Vec<AtomicUsize> = (0..chunks).map(|_| AtomicUsize::new(0)).collect();
                let by: Vec<AtomicUsize> = (0..shares).map(|_| AtomicUsize::new(0)).collect();
                pool.deal(chunks, &|share, chunk| {
                    assert!(share < shares);
                    done[chunk].fetch_add(1, Ordering::Relaxed);
                    by[share].fetch_add(1, Ordering::Relaxed);
                    // Share 0 is slowed: the others take more of the chunks.
                    if share == 0 && shares > 1 {
                        thread::sleep(Duration::from_millis(2));
                    }
                });
                assert!(
                    done.iter().all(|d| d.load(Ordering::Relaxed) == 1),
                    "{shares} {chunks}"
                );
                if shares > 1 && chunks == 96 {
                    let slow = by[0].load(Ordering::Relaxed);
                    assert!(slow * shares < chunks, "share 0 took {slow} of {chunks}");
                }
            }
        }
    }
}
