// Author: Lechnio (https://github.com/Lechnio)
//! The resume cache: attack flags + the position where the run was
//! interrupted, as a dependency-free key=value text file.

use crate::archive::hex;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Everything for lengths < `len` has been checked, and for length `len` the
/// indices < `idx`. (For a dictionary `idx` is the word-rule number and `len` is unused.)
#[derive(Clone, Copy)]
pub struct Resume {
    pub len: usize,
    pub idx: u128,
}

pub enum Outcome {
    Found(String),
    Exhausted,
    Stopped(Resume),
}

/// What a search gets from its caller: the stop request (Ctrl+C) and where to
/// note the matches it cannot confirm.
#[derive(Default)]
pub struct Control {
    pub stop: Arc<AtomicBool>,
    pub possible: crate::check::Possible,
}

impl Control {
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

pub struct State {
    pub archive: String,
    pub size: u64,
    pub head: Vec<u8>,
    /// Identifies the keyspace; a saved position is reused only for the same one.
    pub attack_signature: String,
    pub charset: Option<Vec<u8>>,
    pub min: usize,
    pub max: usize,
    pub wordlist: Option<String>,
    pub gpu: bool,
    pub threads: usize,
    pub position: Resume,
    pub total: u128,
}

pub fn path_for(archive: &Path) -> PathBuf {
    let mut s = archive.as_os_str().to_os_string();
    s.push(".unlockit-resume");
    PathBuf::from(s)
}

/// The first 64 bytes of the file, to tell whether it is still the same archive.
pub fn head_of(archive: &Path) -> Vec<u8> {
    let mut head = Vec::with_capacity(64);
    if let Ok(f) = File::open(archive) {
        let _ = f.take(64).read_to_end(&mut head);
    }
    head
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).filter_map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()).collect()
}

impl State {
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut s = String::new();
        let mut line = |k: &str, v: &dyn std::fmt::Display| {
            let _ = writeln!(s, "{k}={v}");
        };
        line("version", &1);
        line("archive", &self.archive);
        line("size", &self.size);
        line("head", &hex(&self.head));
        line("sig", &self.attack_signature);
        if let Some(c) = &self.charset {
            line("charset", &hex(c));
        }
        line("min", &self.min);
        line("max", &self.max);
        if let Some(w) = &self.wordlist {
            line("wordlist", w);
        }
        line("gpu", &(self.gpu as u8));
        line("threads", &self.threads);
        line("len", &self.position.len);
        line("idx", &self.position.idx);
        line("total", &self.total);
        fs::write(path, s)
    }

    pub fn load(path: &Path) -> Option<State> {
        let raw = fs::read_to_string(path).ok()?;
        let m: std::collections::HashMap<&str, &str> =
            raw.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim(), v.trim())).collect();
        let get = |k: &str| m.get(k).map(|v| v.to_string());
        let num = |k: &str, default| m.get(k).and_then(|x| x.parse().ok()).unwrap_or(default);
        Some(State {
            archive: get("archive")?,
            size: get("size")?.parse().ok()?,
            head: unhex(&get("head").unwrap_or_default()),
            attack_signature: get("sig")?,
            charset: get("charset").map(|h| unhex(&h)),
            min: num("min", 1),
            max: num("max", 8),
            wordlist: get("wordlist"),
            gpu: m.get("gpu") == Some(&"1"),
            threads: num("threads", 0),
            position: Resume { len: num("len", 1), idx: m.get("idx").and_then(|x| x.parse().ok()).unwrap_or(0) },
            total: m.get("total").and_then(|x| x.parse().ok()).unwrap_or(0),
        })
    }
}
