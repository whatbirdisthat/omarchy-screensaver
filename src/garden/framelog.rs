//! `GARDEN_FRAME_CSV=path`: every frame's stage times, the atmosphere's, what the pool's threads
//! did and the process's context switches and page faults, kept in a ring made once and written
//! out as the garden goes, with a short account of the slowest frames on stderr. It is for
//! finding out what the slow frames of a run are: which stage, and whether the threads were
//! kept waiting or the process was put off its cores.

use std::{path::PathBuf, time::Instant};

use super::pool::Stats;
use crate::skyfall::profile::STAGES;

/// Frames kept: the latest this many.
const CAPACITY: usize = 8192;
/// Frames left out of the steady figures: the first frames fill caches and buffers.
const WARMUP: usize = 8;

/// The columns, in order. The stage columns are the garden's names for the profile's sixteen
/// stages, in the order `profile::STAGES` lists them (see `stage_index`).
pub const COLUMNS: [&str; 33] = [
    "frame",
    "start_ms",
    "gap_ms",
    "frame_ms",
    // The profile's stages.
    "sky",
    "rain",
    "clouds",
    "lights",
    "atmosphere",
    "creatures",
    "total",
    "trunks",
    "crowns",
    "spare",
    "heavens",
    "stones",
    "land",
    "lines",
    "clock",
    "limbs",
    // Of the atmosphere.
    "fog",
    "shafts",
    "bloom",
    "finish",
    // The pool.
    "runs",
    "wait_ms",
    "wait_max_ms",
    "caller_slept",
    "worker_slept",
    "late_max_ms",
    // The process, from getrusage.
    "nivcsw",
    "nvcsw",
    "minflt",
];
const FIRST_STAGE: usize = 4;
const FIRST_ATMOSPHERE: usize = FIRST_STAGE + STAGES;
const TOTAL: usize = FIRST_STAGE + 6;

type Row = [f32; COLUMNS.len()];

pub struct FrameLog {
    path: PathBuf,
    rows: Vec<Row>,
    /// Frames logged in all; the ring holds the latest `CAPACITY`.
    logged: usize,
    epoch: Option<Instant>,
    began: Option<Instant>,
    ended: Option<Instant>,
    usage: [i64; 3],
}

/// The process's involuntary and voluntary context switches and minor page faults so far.
fn usage() -> [i64; 3] {
    // SAFETY: getrusage fills the struct it is given; zeroed is a valid rusage.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } != 0 {
        return [0; 3];
    }
    [u.ru_nivcsw, u.ru_nvcsw, u.ru_minflt].map(i64::from)
}

fn ms(ns: u64) -> f32 {
    ns as f32 / 1.0e6
}

impl FrameLog {
    /// A log when `GARDEN_FRAME_CSV` names a file.
    pub fn from_env() -> Option<Self> {
        std::env::var_os("GARDEN_FRAME_CSV")
            .filter(|p| !p.is_empty())
            .map(|p| Self::new(PathBuf::from(p)))
    }

    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            rows: vec![[0.0; COLUMNS.len()]; CAPACITY],
            logged: 0,
            epoch: None,
            began: None,
            ended: None,
            usage: [0; 3],
        }
    }

    /// At the start of a frame.
    pub fn begin(&mut self) {
        let now = Instant::now();
        self.epoch.get_or_insert(now);
        self.began = Some(now);
        self.usage = usage();
    }

    /// At the end of a frame: its stage times as the profile splits them, the atmosphere's
    /// (fog, shafts, bloom, finish) and the pool's stats over it.
    pub fn end(&mut self, stages: &[f32; STAGES], atmosphere: [f32; 4], pool: Stats) {
        let now = Instant::now();
        let (Some(epoch), Some(began)) = (self.epoch, self.began) else {
            return;
        };
        let since = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f32() * 1e3;
        let after = usage();
        let row = &mut self.rows[self.logged % CAPACITY];
        row[0] = self.logged as f32;
        row[1] = since(epoch, began);
        row[2] = self.ended.map_or(0.0, |e| since(e, began));
        row[3] = since(began, now);
        row[FIRST_STAGE..FIRST_ATMOSPHERE].copy_from_slice(stages);
        row[FIRST_ATMOSPHERE..FIRST_ATMOSPHERE + 4].copy_from_slice(&atmosphere);
        let rest = [
            pool.runs as f32,
            ms(pool.wait_ns),
            ms(pool.wait_max_ns),
            pool.caller_slept as f32,
            pool.worker_slept as f32,
            ms(pool.late_max_ns),
        ];
        row[FIRST_ATMOSPHERE + 4..FIRST_ATMOSPHERE + 10].copy_from_slice(&rest);
        for (k, (a, b)) in after.iter().zip(self.usage).enumerate() {
            row[FIRST_ATMOSPHERE + 10 + k] = (a - b) as f32;
        }
        self.logged += 1;
        self.ended = Some(now);
    }

    /// The frames held, oldest first.
    fn held(&self) -> Vec<&Row> {
        let n = self.logged.min(CAPACITY);
        let first = self.logged - n;
        (first..self.logged)
            .map(|k| &self.rows[k % CAPACITY])
            .collect()
    }

    fn csv(&self) -> String {
        let mut out = COLUMNS.join(",") + "\n";
        for row in self.held() {
            let cells: Vec<String> = row
                .iter()
                .enumerate()
                .map(|(k, v)| {
                    if k == 0 || COLUMNS[k].ends_with("slept") || k >= COLUMNS.len() - 3 {
                        format!("{v:.0}")
                    } else {
                        format!("{v:.3}")
                    }
                })
                .collect();
            out += &(cells.join(",") + "\n");
        }
        out
    }

    /// The account of the run: the frame times' spread, all and past the warm-up, and the
    /// slowest frames with what stood out in each.
    pub fn summary(&self) -> String {
        let rows = self.held();
        if rows.is_empty() {
            return "framelog: no frames\n".to_owned();
        }
        let spread = |rows: &[&Row], column: usize| {
            let mut v: Vec<f32> = rows.iter().map(|r| r[column]).collect();
            v.sort_by(f32::total_cmp);
            let at = |q: usize| v[(v.len() * q).div_ceil(100).max(1) - 1];
            let avg = v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
            (avg, at(50), at(90), at(99), v[v.len() - 1])
        };
        let mut out = String::new();
        let steady: Vec<&Row> = rows
            .iter()
            .copied()
            .filter(|r| r[0] as usize >= WARMUP)
            .collect();
        for (name, set) in [("all", &rows), ("steady", &steady)] {
            if set.is_empty() {
                continue;
            }
            let (avg, p50, p90, p99, max) = spread(set, TOTAL);
            out += &format!(
                "framelog {name}: frames={} avg={avg:.2} p50={p50:.2} p90={p90:.2} p99={p99:.2} max={max:.2} ms\n",
                set.len()
            );
        }
        if steady.is_empty() {
            return out;
        }
        // Each column's median over the steady frames, to say what a slow frame spent extra on.
        let medians: Vec<f32> = (0..COLUMNS.len())
            .map(|c| {
                let mut v: Vec<f32> = steady.iter().map(|r| r[c]).collect();
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            })
            .collect();
        let (.., p99, _) = spread(&steady, TOTAL);
        let slow: Vec<&Row> = steady.iter().copied().filter(|r| r[TOTAL] >= p99).collect();
        let mean = |set: &[&Row], c: usize| {
            set.iter().map(|r| f64::from(r[c])).sum::<f64>() / set.len().max(1) as f64
        };
        out += "framelog per frame, steady (all) against slow (>= p99):";
        for c in [
            TOTAL,
            FIRST_ATMOSPHERE + 5,
            FIRST_ATMOSPHERE + 6,
            FIRST_ATMOSPHERE + 7,
            FIRST_ATMOSPHERE + 8,
            FIRST_ATMOSPHERE + 9,
            FIRST_ATMOSPHERE + 10,
            FIRST_ATMOSPHERE + 12,
            2,
        ] {
            out += &format!(
                " {}={:.2}/{:.2}",
                COLUMNS[c],
                mean(&steady, c),
                mean(&slow, c)
            );
        }
        out += "\n";
        let mut slowest = steady.clone();
        slowest.sort_by(|a, b| b[TOTAL].total_cmp(&a[TOTAL]));
        for r in slowest.iter().take(12) {
            let mut extra: Vec<(f32, &str)> = (FIRST_STAGE..FIRST_ATMOSPHERE + 4)
                .filter(|&c| c != TOTAL && c != FIRST_STAGE + 4)
                .map(|c| (r[c] - medians[c], COLUMNS[c]))
                .collect();
            extra.sort_by(|a, b| b.0.total_cmp(&a.0));
            let top: Vec<String> = extra
                .iter()
                .take(3)
                .map(|(v, n)| format!("{n}+{v:.2}"))
                .collect();
            let c = FIRST_ATMOSPHERE + 4;
            out += &format!(
                "framelog slow #{:.0} at {:.0} ms: {:.2} ms; {}; wait_max={:.2} late_max={:.2} slept={:.0}/{:.0} nivcsw={:.0} minflt={:.0} gap={:.2}\n",
                r[0],
                r[1],
                r[TOTAL],
                top.join(" "),
                r[c + 2],
                r[c + 5],
                r[c + 3],
                r[c + 4],
                r[c + 6],
                r[c + 8],
                r[2],
            );
        }
        let mut at: Vec<usize> = slow.iter().map(|r| r[0] as usize).collect();
        at.sort_unstable();
        let apart: Vec<String> = at.windows(2).map(|w| (w[1] - w[0]).to_string()).collect();
        out += &format!("framelog slow frames apart: {}\n", apart.join(" "));
        out
    }
}

impl Drop for FrameLog {
    fn drop(&mut self) {
        if let Err(error) = std::fs::write(&self.path, self.csv()) {
            eprintln!("framelog: could not write {}: {error}", self.path.display());
        }
        eprint!("{}", self.summary());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_logged_lands_in_its_columns() {
        let mut log = FrameLog::new(PathBuf::new());
        let mut stages = [0.0f32; STAGES];
        for (k, s) in stages.iter_mut().enumerate() {
            *s = k as f32;
        }
        for _ in 0..3 {
            log.begin();
            log.end(
                &stages,
                [1.0, 2.0, 3.0, 4.0],
                Stats {
                    runs: 9,
                    wait_ns: 2_000_000,
                    wait_max_ns: 1_500_000,
                    caller_slept: 1,
                    worker_slept: 2,
                    late_max_ns: 250_000,
                },
            );
        }
        let rows = log.held();
        assert_eq!(rows.len(), 3);
        let r = rows[2];
        assert_eq!(r[0], 2.0);
        let col = |name: &str| r[COLUMNS.iter().position(|&c| c == name).unwrap()];
        assert_eq!(col("sky"), 0.0);
        assert_eq!(col("total"), 6.0);
        assert_eq!(col("limbs"), 15.0);
        assert_eq!(col("fog"), 1.0);
        assert_eq!(col("finish"), 4.0);
        assert_eq!(col("runs"), 9.0);
        assert_eq!(col("wait_ms"), 2.0);
        assert_eq!(col("wait_max_ms"), 1.5);
        assert_eq!(col("caller_slept"), 1.0);
        assert_eq!(col("worker_slept"), 2.0);
        assert_eq!(col("late_max_ms"), 0.25);
        assert!(col("nivcsw") >= 0.0 && col("gap_ms") >= 0.0);
        let csv = log.csv();
        assert_eq!(csv.lines().count(), 4);
        assert!(csv.lines().all(|l| l.split(',').count() == COLUMNS.len()));
    }

    #[test]
    fn the_ring_keeps_the_latest_frames_and_the_summary_names_the_slowest() {
        let mut log = FrameLog::new(PathBuf::new());
        let mut stages = [1.0f32; STAGES];
        for k in 0..CAPACITY + 100 {
            // Every 50th frame slow in the land.
            let slow = k % 50 == 7;
            stages[TOTAL - FIRST_STAGE] = if slow { 30.0 } else { 20.0 };
            stages[12] = if slow { 11.0 } else { 1.0 };
            log.begin();
            log.end(&stages, [0.0; 4], Stats::default());
        }
        let rows = log.held();
        assert_eq!(rows.len(), CAPACITY);
        assert_eq!(rows[0][0] as usize, 100);
        assert_eq!(rows[CAPACITY - 1][0] as usize, CAPACITY + 99);
        let summary = log.summary();
        assert!(summary.contains("max=30.00"), "{summary}");
        assert!(summary.contains("p50=20.00"), "{summary}");
        assert!(summary.contains(": 30.00 ms; land+10.00"), "{summary}");
        assert!(summary.contains("apart: 50 50"), "{summary}");
    }
}
