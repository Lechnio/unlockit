// Author: Lechnio (https://github.com/Lechnio)
//! One GPU: runs batches from the shared queue through its `Engine` (OpenCL or
//! CUDA, chosen at compile time per worker) and confirms on the CPU what each
//! batch found.

use super::R;
use super::engine::Engine;
use super::limits::HIT_CAP;
use super::queue::{Batch, Start, WorkQueue};
use crate::archive::Kind;
use crate::candidates::Mask;
use crate::check::{accept, rar3_key_matches, sevenzip_key_matches};
use crate::state::Control;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

const TARGET_BATCH_SECONDS: f64 = 1.0;
const MIN_BATCH: u64 = 1 << 12;
/// The RAR 3.x and 7z kernels return a derived key (8 words) for every
/// candidate instead of filter hits, so their batches are capped.
const MAX_KEY_BATCH: u64 = 1 << 20;
const KEY_OUTPUT_WORDS: usize = 8;
/// Work-items per compute unit in the first batch: enough to fill the GPU at once.
const FIRST_BATCH_PER_CU: u64 = 2048;

/// What all device workers share.
pub(super) struct WorkerCtx<'a> {
    pub kind: &'a Kind,
    pub mask: &'a Mask,
    pub queue: &'a WorkQueue,
    pub tested: &'a AtomicU64,
    pub found: &'a Mutex<Option<String>>,
    pub ctl: &'a Control,
    /// Another worker found the password or failed.
    pub quit: &'a AtomicBool,
}

/// One speed test launch: long enough to be measured, short enough not to be noticed.
const SPEED_TEST_SECONDS: f64 = 0.1;

/// Which of two engines for the same GPU runs the kernel faster, for
/// passwords of `len` characters: true for `a`. The launches take turns, as
/// other programs using the GPU slow down whichever runs at the time, and each
/// engine's best launch counts. Their results are ignored.
pub(super) fn first_is_faster<A: Engine, B: Engine>(a: &mut A, b: &mut B, len: usize, max_items: u64) -> R<(bool, f64)> {
    let items = speed_test_size(a, len, max_items)?;
    timed(b, len, items)?;
    let (mut best_a, mut best_b) = (0f64, 0f64);
    for _ in 0..3 {
        best_a = best_a.max(timed(a, len, items)?);
        best_b = best_b.max(timed(b, len, items)?);
    }
    Ok((best_a >= best_b, best_a / best_b))
}

/// Work-items in a launch of about SPEED_TEST_SECONDS (after a warm-up): grows
/// until a launch is long enough to time, then scales to the target, as
/// growing by steps can overshoot it up to 4 times (seconds of start-up).
fn speed_test_size<E: Engine>(engine: &mut E, len: usize, max_items: u64) -> R<u64> {
    let mut items = (engine.compute_units() * 256).clamp(1, max_items);
    timed(engine, len, items)?;
    loop {
        let speed = timed(engine, len, items)?;
        if items == max_items || items as f64 / speed >= SPEED_TEST_SECONDS / 4.0 {
            return Ok(((speed * SPEED_TEST_SECONDS) as u64).clamp(1, max_items));
        }
        items = (items * 4).min(max_items);
    }
}

/// Work-items per second of one launch.
fn timed<E: Engine>(engine: &mut E, len: usize, items: u64) -> R<f64> {
    let started = Instant::now();
    engine.launch(len, Start::ANY, items)?;
    engine.finish()?;
    Ok(items as f64 / started.elapsed().as_secs_f64().max(1e-6))
}

/// The largest batch and the result buffer it needs: hit ids must fit in u32;
/// key-returning kernels need room for one key per item.
pub(super) fn result_layout(returns_keys: bool, per_item: u64) -> (u64, usize) {
    if returns_keys { (MAX_KEY_BATCH, MAX_KEY_BATCH as usize * KEY_OUTPUT_WORDS) } else { (u32::MAX as u64 / per_item, HIT_CAP + 1) }
}

pub(super) struct Worker<E: Engine> {
    engine: E,
    returns_keys: bool,
    batch: u64,
    max_batch: u64,
}

impl<E: Engine> Worker<E> {
    pub fn new(engine: E, returns_keys: bool, max_batch: u64) -> Self {
        let batch = (engine.compute_units() * FIRST_BATCH_PER_CU).clamp(MIN_BATCH.min(max_batch), max_batch);
        Worker { engine, returns_keys, batch, max_batch }
    }

    /// A pipeline: while the GPU runs batch k+1, the CPU confirms the results
    /// of batch k. On stop, the batch in flight is still finished and confirmed.
    pub fn run(&mut self, c: &WorkerCtx) -> R<()> {
        let mut pending: Option<(Batch, Vec<u32>)> = None;
        loop {
            let started = Instant::now();
            let keep_going = !c.ctl.stopped() && !c.quit.load(Ordering::Relaxed);
            let next = if keep_going { c.queue.take(self.batch) } else { None };
            if let Some(b) = &next {
                self.engine.launch(b.len, c.queue.start(b.first_item), b.items)?;
            }
            if let Some((b, results)) = pending.take() {
                if let Some(pw) = self.confirm(c, &b, &results) {
                    *c.found.lock().unwrap() = Some(pw);
                    c.quit.store(true, Ordering::Relaxed);
                    return Ok(());
                }
                c.tested.fetch_add(b.items * c.queue.per_item, Ordering::Relaxed);
            }
            let Some(b) = next else { return Ok(()) };
            self.engine.finish()?;
            let results = if self.returns_keys { self.read_keys(b.items)? } else { self.read_hits()? };
            // Sized by the items the batch really had: the last batch of a
            // length can be far smaller than asked for. At most x4 per step.
            let wanted = (b.items as f64 * TARGET_BATCH_SECONDS / started.elapsed().as_secs_f64().max(1e-4)) as u64;            self.batch = wanted.min(self.batch.saturating_mul(4)).clamp(MIN_BATCH.min(self.max_batch), self.max_batch);
            pending = Some((b, results));
        }
    }

    /// Ids of the candidates that passed the kernel's filter.
    fn read_hits(&mut self) -> R<Vec<u32>> {
        let mut count = [0u32];
        self.engine.read(0, &mut count)?;
        let hits = count[0] as usize;
        if hits > HIT_CAP {
            crate::warn!("Too many filter hits in one batch ({hits}) - some were not verified; reduce the mask or use --cpu");
        }
        let mut ids = vec![0u32; hits.min(HIT_CAP)];
        if !ids.is_empty() {
            self.engine.read(1, &mut ids)?;
        }
        Ok(ids)
    }

    fn read_keys(&mut self, items: u64) -> R<Vec<u32>> {
        let mut words = vec![0u32; items as usize * KEY_OUTPUT_WORDS];
        self.engine.read(0, &mut words)?;
        Ok(words)
    }

    /// Checks a batch's results on all CPU threads: filter hits get the full
    /// check, derived keys first the cheap one that follows the key derivation.
    fn confirm(&self, c: &WorkerCtx, b: &Batch, results: &[u32]) -> Option<String> {
        let first = b.first_item * c.queue.per_item as u128;
        let full_check = |idx: u128| {
            let mut buf = [0u8; Mask::MAX_LEN];
            let l = c.mask.write(b.len, idx, &mut buf);
            accept(c.kind, &buf[..l], &c.ctl.possible).then(|| crate::check::shown(c.kind, &buf[..l]))
        };
        if self.returns_keys {
            let keys = results.as_chunks::<KEY_OUTPUT_WORDS>().0;
            parallel_find(keys, |i, out| if derived_key_matches(c.kind, out) { full_check(first + i as u128) } else { None })
        } else {
            parallel_find(results, |_, &id| full_check(first + id as u128))
        }
    }
}

/// Runs `test` over `items` on all CPU threads; returns the first password it yields.
fn parallel_find<T: Sync>(items: &[T], test: impl Fn(usize, &T) -> Option<String> + Sync) -> Option<String> {
    let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let per_thread = items.len().div_ceil(threads).max(256);
    thread::scope(|s| {
        let test = &test;
        let workers: Vec<_> = items
            .chunks(per_thread)
            .enumerate()
            .map(|(c, part)| s.spawn(move || part.iter().enumerate().find_map(|(i, x)| test(c * per_thread + i, x))))
            .collect();
        workers.into_iter().find_map(|w| w.join().unwrap())
    })
}

/// Does the key a KDF kernel derived open the archive?
fn derived_key_matches(kind: &Kind, out: &[u32; KEY_OUTPUT_WORDS]) -> bool {
    match kind {
        // SHA-256 digest words, big-endian
        Kind::SevenZip(sz) => {
            let mut key = [0u8; 32];
            for (dst, w) in key.as_chunks_mut::<4>().0.iter_mut().zip(out) {
                *dst = w.to_be_bytes();
            }
            sevenzip_key_matches(sz, &key)
        }
        // RAR 3.x: key from the SHA-1 digest words and the IV, both little-endian
        _ => {
            let mut key = [0u8; 16];
            let mut iv = [0u8; 16];
            for j in 0..4 {
                key[4 * j..4 * j + 4].copy_from_slice(&out[j].to_le_bytes());
                iv[4 * j..4 * j + 4].copy_from_slice(&out[4 + j].to_le_bytes());
            }
            rar3_key_matches(kind, &key, &iv)
        }
    }
}
