// Author: Lechnio (https://github.com/Lechnio)
//! Recognizing archives, encryption methods and extracting hashes
//! (the equivalent of rar2john / zip2john).
//!
//! - `rar5`, `rar4`, `zip`: one parser per format (7z lives in `crate::sevenzip`)
//! - `zip_writer`: the decrypted copy written after the ZipCrypto attack

mod deflate64;
mod ppmd;
mod rar4;
mod rar5;
mod rar_check;
mod unpack29;
mod zip;
mod zip_legacy;
pub mod zip_methods;
mod zip_ses;
#[cfg(test)]
mod zip_tests;
mod zip_writer;

pub use zip::{AttackPlan, EncryptedEntry, first_entry_data, zipcrypto_entry};
pub use zip_ses::Ses;
pub use zip_writer::write_decrypted_zip;
#[cfg(test)]
pub(crate) use rar_check::OldCipher;
pub use rar_check::{RarData, RarOld, rar3_file_matches};
#[cfg(test)]
pub(crate) use rar4::tests as rar4_tests;

use crate::signatures::Signature;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

type R<T> = Result<T, String>;

/// A ZIP file encrypted with ZipCrypto. `data` = the whole encrypted stream
/// (for the auxiliary files, only the 12-byte header).
pub struct ZcFile {
    pub data: Vec<u8>,
    pub check_byte: u8,
    pub crc: u32,
    pub method: u16,
    /// The general purpose flags (Implode's window and trees).
    pub flags: u16,
    pub unp_size: u64,
    /// The header this (stored) file is assumed to start with (see `Options`).
    pub known_start: Vec<u8>,
}

/// What the user asked of the analysis.
#[derive(Clone, Copy)]
pub struct Options {
    /// Take a stored file of a recognised type to start with its type's
    /// header, so wrong passwords are rejected early (--false-extensions turns it off).
    pub trust_extensions: bool,
}

/// The data needed to check passwords.
pub enum Kind {
    Rar5 { salt: [u8; 16], kdf: u8, check: [u8; 8] },
    Rar3Hp { salt: [u8; 8], enc: [u8; 16] },
    /// `known_start`: the header the stored file is assumed to start with (see `Options`).
    /// `data`: the encrypted file, or its first 64 MB (`file.rest` says where the rest is).
    Rar3File { salt: [u8; 8], data: Vec<u8>, crc: u32, unp_size: u64, known_start: Vec<u8>, file: RarData },
    /// A stored file under the RAR 1.5 or 2.0 cipher (CPU only).
    RarOld(Box<RarOld>),
    ZipCrypto { files: Vec<ZcFile> },
    ZipAes { salt: Vec<u8>, klen: usize, verifier: [u8; 2], enc: Vec<u8>, auth: [u8; 10] },
    /// PKWARE Strong Encryption with a password.
    ZipSes(Box<Ses>),
    SevenZip(Box<crate::sevenzip::SevenZip>),
    Pdf(Box<crate::pdf::Pdf>),
    /// A 40-bit PDF whose file key itself is searched: the candidates are keys, not passwords.
    PdfKey(Box<crate::pdf::Pdf>),
}

impl Kind {
    /// The relative cost of testing one password of this length. Only the
    /// stream-hashing KDFs (RAR 3.x, 7z, PDF R6) hash the password in every round, so
    /// their cost grows with its length; the others hash it once.
    pub fn cost_of_length(&self, len: usize) -> f64 {
        match self {
            Kind::SevenZip(sz) => (sz.salt.len() + 2 * len + 8) as f64,
            Kind::Rar3Hp { .. } | Kind::Rar3File { .. } => (2 * len + 11) as f64,
            Kind::Pdf(p) if p.r >= 6 => (len.min(127) + 32) as f64,
            _ => 1.0,
        }
    }
}

pub struct Target {
    pub format: &'static str,
    pub method: String,
    pub details: Vec<String>,
    pub hash: Option<String>,
    pub hashcat_mode: Option<u32>,
    pub kind: Option<Kind>,
    pub note: Option<String>,
    /// ZipCrypto only: a file that allows decrypting without the password.
    pub zipcrypto_attack: Option<AttackPlan>,
    /// The assumption about a file's content the password check relies on, if any.
    pub known_assumption: Option<String>,
}

impl Target {
    pub(crate) fn new(format: &'static str, method: impl Into<String>) -> Self {
        Target {
            format,
            method: method.into(),
            details: vec![],
            hash: None,
            hashcat_mode: None,
            kind: None,
            note: None,
            zipcrypto_attack: None,
            known_assumption: None,
        }
    }

    pub(crate) fn plain(format: &'static str) -> Self {
        let mut t = Target::new(format, "no encryption");
        t.note = Some("the archive is not password-protected".into());
        t
    }

    /// Says which file's header is assumed (or that the user turned this off).
    fn describe_known(&mut self, known: usize, used: Option<(&str, &Signature)>, opts: Options) {
        match used {
            Some((name, s)) => {
                self.details.push(format!(
                    "Known start : {name} is taken to be a real {} - its {} B header rejects wrong passwords early",
                    s.name,
                    s.known_prefix().len()
                ));
                self.known_assumption = Some(format!("{name} is a real {}", s.name));
            }
            None if !opts.trust_extensions && known > 0 => {
                self.details.push(format!("Known start : not used (--false-extensions); {known} stored file(s) of a known type"));
            }
            None => {}
        }
    }
}

pub fn analyze(path: &Path, opts: Options) -> R<Target> {
    let mut rd = Rd::open(path)?;
    let head = rd.at_most(0, 8 << 20)?;

    if head.starts_with(b"PK\x03\x04") {
        return zip::analyze(rd, opts);
    }
    // before the signature scans below: a PDF may embed any other file
    if find(&head[..head.len().min(1024)], crate::pdf::SIGNATURE).is_some() {
        return crate::pdf::analyze(path, opts.trust_extensions);
    }
    // a text file whose first line is a $pdf$ hash (also John's "name:$pdf$...")
    let text = head.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&head).trim_ascii_start();
    let line = text.split(|&c| c == b'\n').next().unwrap_or_default().trim_ascii_end();
    if line.len() < 4096 && line.iter().all(|c| c.is_ascii_graphic() || *c == b' ') && find(line, crate::pdf::HASH_PREFIX).is_some() {
        return crate::pdf::from_hash(&String::from_utf8_lossy(line));
    }
    if let Some(p) = find(&head, crate::sevenzip::SIGNATURE) {
        let t = crate::sevenzip::analyze(&mut |off, n| rd.at(off, n), p as u64, path)?;
        return Ok(with_sfx_note(t, p));
    }
    if let Some(p) = find(&head, rar5::SIGNATURE) {
        return Ok(with_sfx_note(rar5::analyze(&mut rd, p as u64)?, p));
    }
    if let Some(p) = find(&head, rar4::SIGNATURE) {
        return Ok(with_sfx_note(rar4::analyze(&mut rd, p as u64, opts)?, p));
    }
    // a ZIP behind an SFX stub: found by its central directory at the end
    zip::analyze(rd, opts).map_err(|_| "unknown file format (supported: RAR 3.x/4.x, RAR5, ZIP, 7z, PDF, a $pdf$ hash)".into())
}

fn with_sfx_note(mut t: Target, p: usize) -> Target {
    if p > 0 {
        t.details.insert(0, format!("Self-extracting archive (SFX), data starts at byte {p}"));
    }
    t
}

// ------------------------------------------------------------------ reading helpers

/// Bounds-checked reads of the archive file.
struct Rd {
    f: File,
    len: u64,
    path: std::path::PathBuf,
}

impl Rd {
    fn open(path: &Path) -> R<Self> {
        let f = File::open(path).map_err(|e| format!("cannot open file: {e}"))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        Ok(Rd { f, len, path: path.to_path_buf() })
    }

    fn at(&mut self, off: u64, n: usize) -> R<Vec<u8>> {
        if off.checked_add(n as u64).is_none_or(|e| e > self.len) {
            return Err("corrupted archive (read past end of file)".into());
        }
        self.f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        let mut v = vec![0; n];
        self.f.read_exact(&mut v).map_err(|e| e.to_string())?;
        Ok(v)
    }

    fn at_most(&mut self, off: u64, n: usize) -> R<Vec<u8>> {
        let n = n.min(self.len.saturating_sub(off) as usize);
        self.at(off, n)
    }
}

pub fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        let _ = write!(s, "{x:02x}");
    }
    s
}

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn le64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

fn sub(b: &[u8], from: usize, len: usize) -> R<&[u8]> {
    b.get(from..from + len).ok_or_else(|| "corrupted header".to_string())
}
