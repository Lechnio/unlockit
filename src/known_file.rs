// Author: Lechnio (https://github.com/Lechnio)
//! --known-file: decrypting a ZipCrypto archive from the original of one of
//! its files. The original is matched to an entry by size and CRC; for a
//! deflated entry its compressed bytes are reproduced by recompressing the
//! original the way common archivers do, and the variant whose length matches
//! the archive exactly becomes the known plaintext of the attack.

use crate::archive::{self, EncryptedEntry};
use crate::zipcrypto_attack::{self, Keys};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

type R<T> = Result<T, String>;

/// Known plaintext bytes handed to the attack; more only slow its first stage.
const PLAIN_USED: usize = 256;

/// Recovers the keys of the ZipCrypto archive at `archive` from `original`.
pub fn recover_keys(archive: &Path, original: &Path) -> R<Keys> {
    let content = std::fs::read(original).map_err(|e| format!("cannot read {}: {e}", original.display()))?;
    let crc = crc32fast::hash(&content);
    let entry = archive::zipcrypto_entry(archive, content.len() as u64, crc, PLAIN_USED)?.ok_or_else(|| {
        format!("no ZipCrypto-encrypted file in the archive has the size and CRC of {} - it is not one of its files", original.display())
    })?;
    crate::info!("{} is the archive's {} (same size and CRC)", original.display(), entry.name);

    let variants = match entry.method {
        0 => vec![("stored as is".to_string(), content)],
        8 => {
            let found = recompressions(&content, entry.packed);
            if found.is_empty() {
                return Err(format!(
                    "could not reproduce how {} was compressed (no deflate setting gives its {} bytes); \
                     the archiver used may not be one unlockit can imitate",
                    entry.name, entry.packed
                ));
            }
            found
        }
        m => return Err(format!("{} uses compression method {m}, which unlockit cannot reproduce", entry.name)),
    };

    for (how, plain) in &variants {
        crate::info!("Known-plaintext attack with the content {how} ...");
        let started = std::time::Instant::now();
        if let Some(keys) = zipcrypto_attack::attack(&known(&entry, plain), &|_, _| {}) {
            crate::info!("Keys found in {}", crate::log::dur(started.elapsed().as_secs_f64()));
            return Ok(keys);
        }
    }
    Err("the attack found no keys with any reproduction of the file".into())
}

/// The check byte and the first bytes of the stream, in a row.
fn known<'a>(entry: &'a EncryptedEntry, plain: &[u8]) -> zipcrypto_attack::Known<'a> {
    let mut run = vec![entry.check_byte];
    run.extend_from_slice(&plain[..plain.len().min(PLAIN_USED).min(entry.data.len() - zipcrypto_attack::HEADER_LEN)]);
    zipcrypto_attack::Known { cipher: &entry.data, offset: zipcrypto_attack::HEADER_LEN - 1, plain: run, extra: vec![] }
}

/// Deflate outputs of `content` that are exactly `packed` bytes long, with how each was made.
fn recompressions(content: &[u8], packed: u64) -> Vec<(String, Vec<u8>)> {
    let mut out = vec![];
    let mut tried = vec![];
    for level in 1..=9 {
        let mut e = flate2::write::DeflateEncoder::new(vec![], flate2::Compression::new(level));
        if e.write_all(content).is_ok()
            && let Ok(bytes) = e.finish()
        {
            tried.push(bytes.len());
            if bytes.len() as u64 == packed {
                out.push((format!("deflated (level {level})"), bytes));
            }
        }
    }
    match seven_zip() {
        Some(exe) => {
            for level in [1, 3, 5, 7, 9] {
                match seven_zip_deflate(&exe, content, level) {
                    Ok(bytes) => {
                        tried.push(bytes.len());
                        if bytes.len() as u64 == packed {
                            out.push((format!("deflated by 7-Zip (-mx{level})"), bytes));
                        }
                    }
                    Err(e) => crate::warn!("7-Zip: {e}"),
                }
            }
        }
        None => crate::info!("7-Zip not found - only unlockit's own deflate is tried (install 7-Zip to match archives it made)"),
    }
    if out.is_empty() {
        crate::info!("The archive has {packed} compressed bytes; the reproductions had {tried:?}");
    }
    out
}

/// 7z.exe: on the PATH, in the usual folders, or where the registry says.
fn seven_zip() -> Option<PathBuf> {
    let mut candidates = vec![PathBuf::from("7z")];
    for dir in ["C:/Program Files/7-Zip", "C:/Program Files (x86)/7-Zip"] {
        candidates.push(Path::new(dir).join("7z.exe"));
    }
    if let Ok(out) = Command::new("reg").args(["query", r"HKLM\SOFTWARE\7-Zip", "/v", "Path"]).output() {
        let text = String::from_utf8_lossy(&out.stdout);
        if let Some(dir) = text.lines().find_map(|l| l.split("REG_SZ").nth(1)) {
            candidates.push(Path::new(dir.trim()).join("7z.exe"));
        }
    }
    candidates.into_iter().find(|exe| Command::new(exe).arg("i").output().is_ok_and(|o| o.status.success()))
}

/// `content` deflated by 7-Zip at `level`, through a temporary unencrypted ZIP.
fn seven_zip_deflate(exe: &Path, content: &[u8], level: u32) -> R<Vec<u8>> {
    let dir = std::env::temp_dir().join(format!("unlockit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (input, zip) = (dir.join("original"), dir.join(format!("level{level}.zip")));
    let result = (|| {
        std::fs::write(&input, content).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&zip);
        let status = Command::new(exe)
            .args(["a", "-tzip", "-mm=Deflate", &format!("-mx={level}"), "-y"])
            .arg(&zip)
            .arg(&input)
            .output()
            .map_err(|e| e.to_string())?;
        if !status.status.success() {
            return Err(format!("7z failed at -mx{level}"));
        }
        archive::first_entry_data(&zip)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}
