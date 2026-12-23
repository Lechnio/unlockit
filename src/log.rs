// Author: Lechnio (https://github.com/Lechnio)
//! Console logging: `HH:MM:SS [LEVEL] message`. The window also gets every
//! line (`set_sink`) and the latest progress (`latest`).

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;

static SINK: Mutex<Option<Sender<String>>> = Mutex::new(None);
static LATEST: Mutex<Option<Snapshot>> = Mutex::new(None);
static INTERACTIVE: AtomicBool = AtomicBool::new(true);

pub fn emit(level: &str, msg: String) {
    let ts = chrono::Local::now().format("%H:%M:%S");
    let line = format!("{ts} [{level}] {msg}");
    println!("{line}");
    if let Some(tx) = SINK.lock().unwrap().as_ref() {
        let _ = tx.send(line);
    }
}

/// Every following line also goes to `tx` (the window's log view).
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn set_sink(tx: Option<Sender<String>>) {
    *SINK.lock().unwrap() = tx;
}

/// Whether a question can be put to someone (not in the window).
pub fn interactive() -> bool {
    INTERACTIVE.load(Ordering::Relaxed)
}

#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn set_interactive(on: bool) {
    INTERACTIVE.store(on, Ordering::Relaxed);
}

/// The state of the running search, for a progress bar.
#[derive(Clone, Copy, Default)]
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub struct Snapshot {
    pub done: u128,
    pub total: u128,
    /// Candidates per second (0 until the first report).
    pub speed: f64,
    /// Seconds left (NaN until the first report).
    pub remaining: f64,
}

/// The latest progress; `None` before a search starts.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn latest() -> Option<Snapshot> {
    *LATEST.lock().unwrap()
}

#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn clear_latest() {
    *LATEST.lock().unwrap() = None;
}

#[macro_export]
macro_rules! info { ($($t:tt)*) => { $crate::log::emit("INFO", format!($($t)*)) } }
#[macro_export]
macro_rules! warn { ($($t:tt)*) => { $crate::log::emit("WARN", format!($($t)*)) } }
#[macro_export]
macro_rules! error { ($($t:tt)*) => { $crate::log::emit("ERROR", format!($($t)*)) } }

/// Groups digits by thousands: 1234567 -> "1 234 567".
pub fn num(n: u128) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

pub fn dur(sec: f64) -> String {
    if !sec.is_finite() {
        return "?".into();
    }
    for (unit, div) in [("y", 31_536_000.0), ("d", 86_400.0), ("h", 3_600.0), ("min", 60.0)] {
        if sec >= div {
            return format!("{:.1} {unit}", sec / div);
        }
    }
    format!("{sec:.0} s")
}

/// Periodic progress line. The speed is that of the last minute, not an
/// average since the start; the remaining time weighs each candidate by its
/// cost, as longer passwords are slower for some formats.
pub struct Progress {
    /// The keyspace in search order: (candidates, cost of one).
    workload: Vec<(u128, f64)>,
    total: u128,
    skipped: u128,
    started: Instant,
    last_report: f64,
    /// Earlier reports within the window: (seconds, done).
    history: VecDeque<(f64, u128)>,
}

impl Progress {
    const INTERVAL_S: f64 = 5.0;
    const WINDOW_S: f64 = 60.0;

    pub fn new(workload: Vec<(u128, f64)>, skipped: u128) -> Self {
        let total = workload.iter().map(|&(n, _)| n).sum();
        Progress { workload, total, skipped, started: Instant::now(), last_report: 0.0, history: VecDeque::new() }
    }

    /// The cost of the first `done` candidates.
    fn work(&self, done: u128) -> f64 {
        let mut left = done;
        let mut work = 0.0;
        for &(n, cost) in &self.workload {
            let here = left.min(n);
            work += here as f64 * cost;
            left -= here;
        }
        work
    }

    /// `done` = all candidates behind us, including the skipped ones.
    pub fn update(&mut self, done: u128) {
        let now = self.started.elapsed().as_secs_f64();
        {
            let mut latest = LATEST.lock().unwrap();
            let last = latest.unwrap_or(Snapshot { speed: 0.0, remaining: f64::NAN, ..Default::default() });
            *latest = Some(Snapshot { done, total: self.total, ..last });
        }
        if now - self.last_report < Self::INTERVAL_S || done <= self.skipped {
            return;
        }
        self.last_report = now;
        while self.history.front().is_some_and(|&(t, _)| now - t > Self::WINDOW_S) {
            self.history.pop_front();
        }
        let (since, done_then) = self.history.front().copied().unwrap_or((0.0, self.skipped));
        self.history.push_back((now, done));

        let seconds = now - since;
        let speed = (done - done_then) as f64 / seconds;
        let work_speed = (self.work(done) - self.work(done_then)) / seconds;
        let remaining = (self.work(self.total) - self.work(done)) / work_speed;
        *LATEST.lock().unwrap() = Some(Snapshot { done, total: self.total, speed, remaining });
        crate::info!(
            "Progress: {} / {} ({:.3}%), {} H/s, remaining ~{}",
            num(done),
            num(self.total),
            100.0 * done as f64 / self.total as f64,
            num(speed as u128),
            dur(remaining)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_weighs_each_candidate_by_its_cost() {
        let p = Progress::new(vec![(10, 1.0), (100, 3.0)], 0);
        assert_eq!(p.total, 110);
        assert_eq!(p.work(0), 0.0);
        assert_eq!(p.work(10), 10.0);
        assert_eq!(p.work(20), 40.0);
        assert_eq!(p.work(110), 310.0);
    }
}
