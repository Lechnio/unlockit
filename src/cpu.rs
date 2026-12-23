// Author: Lechnio (https://github.com/Lechnio)
//! CPU cracking on all threads.

use crate::archive::Kind;
use crate::candidates::{Dict, DictJobs, Jobs, Mask, MaskJobs};
use crate::check::{accept, cpu_batch};
use crate::log::Progress;
use crate::state::{Control, Outcome, Resume};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

pub fn run_mask(kind: &Kind, mask: &Mask, threads: usize, ctl: &Control, resume: Option<Resume>) -> Outcome {
    let workload = mask.workload(|len| kind.cost_of_length(len));
    run(kind, &MaskJobs::new(mask, cpu_batch(kind)), workload, threads, ctl, resume)
}

pub fn run_dict(kind: &Kind, dict: &Dict, threads: usize, ctl: &Control, resume: Option<Resume>) -> Outcome {
    let workload = vec![(dict.total(), 1.0)];
    run(kind, &DictJobs::new(dict, cpu_batch(kind)), workload, threads, ctl, resume)
}

/// Workers take jobs in increasing order and always finish the job they took,
/// so once all of them have exited, every job below `next` has been fully
/// tested: that is the exact resume point.
fn run<J: Jobs>(kind: &Kind, jobs: &J, workload: Vec<(u128, f64)>, threads: usize, ctl: &Control, resume: Option<Resume>) -> Outcome {
    let first = resume.map(|r| jobs.job_of(r)).unwrap_or(0);
    let skipped = jobs.candidates_before(first);
    let next = AtomicU64::new(first);
    let tested = AtomicU64::new(0);
    let running = AtomicUsize::new(threads);
    let found: Mutex<Option<Vec<u8>>> = Mutex::new(None);
    let hit = AtomicBool::new(false);

    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while !ctl.stopped() && !hit.load(Ordering::Relaxed) {
                    let job = next.fetch_add(1, Ordering::Relaxed);
                    if job >= jobs.count() {
                        break;
                    }
                    if let Some(pw) = jobs.find(job, |pw| accept(kind, pw, &ctl.possible)) {
                        *found.lock().unwrap() = Some(pw);
                        hit.store(true, Ordering::Relaxed);
                        break;
                    }
                    let size = jobs.candidates_before(job + 1) - jobs.candidates_before(job);
                    tested.fetch_add(size as u64, Ordering::Relaxed);
                }
                running.fetch_sub(1, Ordering::Release);
            });
        }
        let mut progress = Progress::new(workload, skipped);
        while running.load(Ordering::Acquire) > 0 {
            thread::sleep(Duration::from_millis(200));
            progress.update(skipped + tested.load(Ordering::Relaxed) as u128);
        }
    });

    if let Some(pw) = found.into_inner().unwrap() {
        return Outcome::Found(crate::check::shown(kind, &pw));
    }
    let next = next.into_inner().min(jobs.count());
    if next < jobs.count() { Outcome::Stopped(jobs.resume_point(next)) } else { Outcome::Exhausted }
}
