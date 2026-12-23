// Author: Lechnio (https://github.com/Lechnio)
//! ZIP: the central directory, WinZip AES and ZipCrypto (with its
//! known-plaintext attack plan).

use super::{Kind, Options, R, Rd, Target, ZcFile, hex, le16, le32, le64, sub, zip_methods, zip_ses};
use crate::signatures::{self, Signature};
use crate::zipcrypto_attack;
use std::path::Path;

pub(super) const ENCRYPTED: u16 = 0x0001;
pub(super) const DATA_DESCRIPTOR: u16 = 0x0008;
pub(super) const STRONG_ENCRYPTION: u16 = 0x0040;
const METHOD_STORED: u16 = 0;
const METHOD_DEFLATED: u16 = 8;
const METHOD_AES: u16 = 99;
/// ZipCrypto's encryption header before every file's data.
pub(super) const HEADER_LEN: u64 = 12;
const MAX_TEST_FILE: u64 = 64 << 20;
/// ZipCrypto files whose check bytes are used: fewer false hits.
const CHECK_FILES: usize = 3;

pub(super) struct ZipEntry {
    pub name: String,
    pub raw_name: Vec<u8>,
    pub version_made: u16,
    pub version_needed: u16,
    pub flags: u16,
    pub method: u16,
    pub time: u16,
    pub date: u16,
    pub external_attributes: u32,
    pub crc: u32,
    pub csize: u64,
    pub usize: u64,
    pub lho: u64,
    pub aes: Option<AesExtra>,
}

impl ZipEntry {
    fn is_encrypted(&self) -> bool {
        self.flags & ENCRYPTED != 0
    }

    pub fn is_zipcrypto(&self) -> bool {
        self.is_encrypted() && self.aes.is_none() && self.flags & STRONG_ENCRYPTION == 0
    }

    /// ZipCrypto's check byte: the last byte of the decrypted 12-byte header.
    fn check_byte(&self) -> u8 {
        if self.flags & DATA_DESCRIPTOR != 0 { (self.time >> 8) as u8 } else { (self.crc >> 24) as u8 }
    }

    /// Lower is better: how surely and fast this ZipCrypto file confirms a
    /// password (see `zip_methods::rank`), then the smallest. An empty file
    /// has nothing but its check byte (its CRC is 0).
    fn verification_rank(&self) -> (bool, u8, u64) {
        (self.usize == 0, zip_methods::rank(self.method), self.csize)
    }
}

/// The WinZip AES extra field (0x9901).
#[derive(Clone, Copy)]
pub(super) struct AesExtra {
    version: u16,
    strength: u8,
    method: u16,
}

/// An open ZIP: its central directory, and its entries' data kept apart so an
/// entry can be borrowed while its data is read.
pub(super) struct ZipFile {
    pub data: EntryData,
    pub entries: Vec<ZipEntry>,
}

/// Reads the data of the entries.
pub(super) struct EntryData {
    pub rd: Rd,
    /// Data prepended to the ZIP (e.g. an SFX stub) shifts every stored offset.
    sfx_shift: u64,
}

impl EntryData {
    /// The local header's length, i.e. where the data starts relative to it.
    fn local_header_len(&mut self, e: &ZipEntry) -> R<u64> {
        let lh = self.rd.at(e.lho + self.sfx_shift, 30)?;
        if &lh[..4] != b"PK\x03\x04" {
            return Err("corrupted ZIP local header".into());
        }
        Ok(30 + le16(&lh, 26) as u64 + le16(&lh, 28) as u64)
    }

    /// Where an entry's (possibly encrypted) data starts.
    pub fn offset(&mut self, e: &ZipEntry) -> R<u64> {
        Ok(e.lho + self.sfx_shift + self.local_header_len(e)?)
    }

    /// The first `n` bytes of an entry's data.
    pub fn read(&mut self, e: &ZipEntry, n: u64) -> R<Vec<u8>> {
        let start = self.offset(e)?;
        self.rd.at(start, n as usize)
    }
}

impl ZipFile {
    pub fn open(path: &Path) -> R<Self> {
        Self::read(Rd::open(path)?)
    }

    fn read(mut rd: Rd) -> R<Self> {
        let tail_len = rd.len.min(65_557) as usize;
        let tail = rd.at(rd.len - tail_len as u64, tail_len)?;
        let ep = tail.windows(4).rposition(|w| w == b"PK\x05\x06").ok_or("ZIP central directory not found")?;
        let eocd_pos = rd.len - tail_len as u64 + ep as u64;
        let e = sub(&tail, ep, 22)?;
        let mut total = le16(e, 10) as u64;
        let mut cd_size = le32(e, 12) as u64;
        let mut cd_off = le32(e, 16) as u64;
        let mut cd_end = eocd_pos;
        if (total == 0xffff || cd_size == 0xffff_ffff || cd_off == 0xffff_ffff) && eocd_pos >= 20 {
            let loc = rd.at(eocd_pos - 20, 20)?;
            if &loc[..4] == b"PK\x06\x07" {
                let zpos = le64(&loc, 8);
                let z = rd.at(zpos, 56)?;
                if &z[..4] == b"PK\x06\x06" {
                    total = le64(&z, 32);
                    cd_size = le64(&z, 40);
                    cd_off = le64(&z, 48);
                    cd_end = zpos;
                }
            }
        }
        let sfx_shift = cd_end.saturating_sub(cd_off + cd_size);
        if cd_size > 256 << 20 {
            return Err("ZIP central directory is too large".into());
        }
        let cd = rd.at(cd_off + sfx_shift, cd_size as usize)?;
        let entries = central_directory(&cd, total)?;
        Ok(ZipFile { data: EntryData { rd, sfx_shift }, entries })
    }
}

fn central_directory(cd: &[u8], total: u64) -> R<Vec<ZipEntry>> {
    let mut entries = vec![];
    let mut p = 0usize;
    for _ in 0..total {
        let h = sub(cd, p, 46)?;
        if &h[..4] != b"PK\x01\x02" {
            break;
        }
        let (nl, el, cl) = (le16(h, 28) as usize, le16(h, 30) as usize, le16(h, 32) as usize);
        let raw_name = sub(cd, p + 46, nl)?;
        let mut en = ZipEntry {
            name: String::from_utf8_lossy(raw_name).to_string(),
            raw_name: raw_name.to_vec(),
            version_made: le16(h, 4),
            version_needed: le16(h, 6),
            flags: le16(h, 8),
            method: le16(h, 10),
            time: le16(h, 12),
            date: le16(h, 14),
            external_attributes: le32(h, 38),
            crc: le32(h, 16),
            csize: le32(h, 20) as u64,
            usize: le32(h, 24) as u64,
            lho: le32(h, 42) as u64,
            aes: None,
        };
        let mut ex = sub(cd, p + 46 + nl, el)?;
        while ex.len() >= 4 {
            let (id, l) = (le16(ex, 0), le16(ex, 2) as usize);
            let body = ex.get(4..4 + l).unwrap_or(&[]);
            if id == 0x0001 {
                // ZIP64: the 64-bit values of the fields that are 0xffffffff, in this order
                let mut o = 0;
                for field in [&mut en.usize, &mut en.csize, &mut en.lho] {
                    if *field == 0xffff_ffff && o + 8 <= body.len() {
                        *field = le64(body, o);
                        o += 8;
                    }
                }
            } else if id == 0x9901 && body.len() >= 7 {
                en.aes = Some(AesExtra { version: le16(body, 0), strength: body[4], method: le16(body, 5) });
            }
            ex = ex.get(4 + l..).unwrap_or(&[]);
        }
        entries.push(en);
        p += 46 + nl + el + cl;
    }
    Ok(entries)
}

// ------------------------------------------------------------------ lookups for --known-file

/// A ZipCrypto entry: the start of its encrypted stream and what it holds.
pub struct EncryptedEntry {
    pub name: String,
    pub method: u16,
    /// Bytes of the encrypted stream (from the 12-byte header) after the header.
    pub packed: u64,
    /// The first bytes of the encrypted stream, its header included.
    pub data: Vec<u8>,
    pub check_byte: u8,
}

/// The ZipCrypto entry of the ZIP at `path` whose content has this size and
/// CRC, i.e. whose original the user has.
pub fn zipcrypto_entry(path: &Path, size: u64, crc: u32, prefix: usize) -> R<Option<EncryptedEntry>> {
    let ZipFile { mut data, entries } = ZipFile::open(path)?;
    let Some(e) = entries.iter().find(|e| e.is_zipcrypto() && e.usize == size && e.crc == crc && e.csize >= HEADER_LEN) else {
        return Ok(None);
    };
    Ok(Some(EncryptedEntry {
        name: e.name.clone(),
        method: e.method,
        packed: e.csize - HEADER_LEN,
        data: data.read(e, e.csize.min(HEADER_LEN + prefix as u64))?,
        check_byte: e.check_byte(),
    }))
}

/// The (unencrypted) data of the first entry of the ZIP at `path`.
pub fn first_entry_data(path: &Path) -> R<Vec<u8>> {
    let ZipFile { mut data, entries } = ZipFile::open(path)?;
    let e = entries.first().ok_or("empty ZIP")?;
    data.read(e, e.csize)
}

// ------------------------------------------------------------------ analysis

pub(super) fn analyze(rd: Rd, opts: Options) -> R<Target> {
    let ZipFile { mut data, entries } = ZipFile::read(rd)?;
    let enc: Vec<&ZipEntry> = entries.iter().filter(|e| e.is_encrypted() && !e.name.ends_with('/')).collect();
    if enc.is_empty() {
        // SES can encrypt the central directory too; the local headers still say so
        return match first_local_entry(&mut data)? {
            Some(e) if e.flags & STRONG_ENCRYPTION != 0 => strong_encryption(&mut data, &[&e], true),
            _ => Ok(Target::plain("ZIP")),
        };
    }
    if enc.iter().any(|e| e.flags & STRONG_ENCRYPTION != 0) {
        let ses: Vec<&ZipEntry> = enc.iter().copied().filter(|e| e.flags & STRONG_ENCRYPTION != 0).collect();
        return strong_encryption(&mut data, &ses, false);
    }
    let aes = enc.iter().filter(|e| e.method == METHOD_AES).filter_map(|&e| Some((e, e.aes?))).min_by_key(|(e, _)| e.csize);
    match aes {
        Some((e, extra)) => winzip_aes(&mut data, e, extra, enc.len()),
        None => zipcrypto(&mut data, &enc, opts),
    }
}

/// The first file by its local header (for an archive whose central directory is encrypted).
fn first_local_entry(data: &mut EntryData) -> R<Option<ZipEntry>> {
    let Ok(lh) = data.rd.at(data.sfx_shift, 30) else { return Ok(None) };
    if &lh[..4] != b"PK\x03\x04" {
        return Ok(None);
    }
    let raw_name = data.rd.at(data.sfx_shift + 30, le16(&lh, 26) as usize)?;
    Ok(Some(ZipEntry {
        name: String::from_utf8_lossy(&raw_name).to_string(),
        raw_name,
        version_made: 0,
        version_needed: le16(&lh, 4),
        flags: le16(&lh, 6),
        method: le16(&lh, 8),
        time: le16(&lh, 10),
        date: le16(&lh, 12),
        external_attributes: 0,
        crc: le32(&lh, 14),
        csize: le32(&lh, 18) as u64,
        usize: le32(&lh, 22) as u64,
        lho: 0,
        aes: None,
    }))
}

/// PKWARE Strong Encryption: the smallest file's Decryption Header checks the password.
fn strong_encryption(data: &mut EntryData, ses: &[&ZipEntry], cd_encrypted: bool) -> R<Target> {
    let e = *ses.iter().min_by_key(|e| e.csize).ok_or("no encrypted files")?;
    // the header is at most 2 + 16 + 4 + 256 KB; with an encrypted directory the size is unknown
    let max = 1 << 19;
    let len = if cd_encrypted || e.csize == 0 { max } else { e.csize.min(max) };
    let start = data.offset(e)?;
    let d = data.rd.at_most(start, len as usize)?;
    let h = zip_ses::parse(&d, e.crc, e.usize)?;
    let alg = zip_ses::algorithm_name(h.alg, h.bitlen);
    let mut t = Target::new("ZIP", format!("PKWARE Strong Encryption (SES), {alg}, key: SHA-1 (CryptDeriveKey)"));
    if cd_encrypted {
        t.details.push("Central dir : encrypted (file names hidden); checked through the first file".into());
    } else {
        t.details.push(test_file_line(e, ses.len()));
    }
    t.details.extend(h.details());
    if h.certificates_only() {
        t.note = Some("the files are encrypted for certificate holders (public-key encryption) - there is no password; \
                      only a recipient's private key opens them"
            .into());
        return Ok(t);
    }
    if h.cipher().is_none() {
        t.note = Some(format!("{alg} is not supported (only AES-128/192/256 and 3DES-112/168)"));
        return Ok(t);
    }
    t.kind = Some(Kind::ZipSes(Box::new(h.into_ses()?)));
    Ok(t)
}

fn test_file_line(e: &ZipEntry, encrypted: usize) -> String {
    format!("Test file   : {} ({} B packed, {} B), encrypted files: {encrypted}", e.name, e.csize, e.usize)
}

fn winzip_aes(data: &mut EntryData, e: &ZipEntry, aes: AesExtra, encrypted: usize) -> R<Target> {
    let klen = match aes.strength {
        1 => 16,
        2 => 24,
        3 => 32,
        _ => return Err("unknown AES encryption strength".into()),
    };
    let slen = klen / 2;
    if e.csize > MAX_TEST_FILE {
        return Err("the smallest encrypted file is larger than 64 MB".into());
    }
    let d = data.read(e, e.csize)?;
    if d.len() < slen + 12 {
        return Err("corrupted AES data".into());
    }
    let (salt, ver, encd, auth) = (&d[..slen], &d[slen..slen + 2], &d[slen + 2..d.len() - 10], &d[d.len() - 10..]);
    let mut t = Target::new("ZIP", format!("WinZip AES-{} (CTR), key: PBKDF2-HMAC-SHA1 × 1000, AE-{}", klen * 8, aes.version));
    t.details.push(test_file_line(e, encrypted));
    t.details.push(format!("Compression : method {}", aes.method));
    t.details.push(format!("Salt        : {}", hex(salt)));
    t.details.push(format!("Verifier    : {}", hex(ver)));
    t.details.push(format!("HMAC        : {}", hex(auth)));
    t.hash = Some(format!("$zip2$*0*{}*0*{}*{}*{:x}*{}*{}*$/zip2$", aes.strength, hex(salt), hex(ver), encd.len(), hex(encd), hex(auth)));
    t.hashcat_mode = Some(13600);
    t.kind = Some(Kind::ZipAes {
        salt: salt.to_vec(),
        klen,
        verifier: ver.try_into().unwrap(),
        enc: encd.to_vec(),
        auth: auth.try_into().unwrap(),
    });
    Ok(t)
}

fn zipcrypto(data: &mut EntryData, enc: &[&ZipEntry], opts: Options) -> R<Target> {
    let mut zc: Vec<&ZipEntry> = enc.iter().copied().filter(|e| e.method != METHOD_AES && e.csize >= HEADER_LEN).collect();
    if zc.is_empty() {
        return Err("no ZipCrypto files to analyze".into());
    }
    // The test file is the one that proves a password best.
    zc.sort_by_key(|e| e.verification_rank());

    // stored files of a recognised type: their first bytes are known
    let known: Vec<(&ZipEntry, &'static Signature)> = zc
        .iter()
        .filter(|e| e.method == METHOD_STORED && e.csize >= HEADER_LEN + 4)
        .filter_map(|&e| Some((e, signatures::for_name(&e.name)?)))
        .filter(|(e, s)| e.usize >= s.known_prefix().len() as u64)
        .collect();
    // A deflated test file is already checked fast and surely; a known header only helps a stored one.
    let helps = zc[0].method == METHOD_STORED;
    let known_pick = (opts.trust_extensions && helps)
        .then(|| known.iter().max_by_key(|(e, s)| (s.known_prefix().len(), std::cmp::Reverse(e.csize))).copied())
        .flatten();
    if let Some((e, _)) = known_pick {
        zc.retain(|x| !std::ptr::eq(*x, e));
        zc.insert(0, e);
    }

    let main = zc[0];
    if main.csize > MAX_TEST_FILE {
        return Err("the smallest encrypted file is larger than 64 MB".into());
    }
    let mut files = vec![];
    for (i, e) in zc.iter().take(CHECK_FILES).enumerate() {
        let stream = data.read(e, if i == 0 { e.csize } else { HEADER_LEN })?;
        let known_start = if i == 0 { known_pick.map(|(_, s)| s.known_prefix()).unwrap_or_default() } else { vec![] };
        files.push(ZcFile { data: stream, check_byte: e.check_byte(), crc: e.crc, method: e.method, flags: e.flags, unp_size: e.usize, known_start });
    }

    let mut t = Target::new("ZIP", "ZipCrypto (traditional PKWARE encryption, weak)");
    t.details.push(test_file_line(main, enc.len()));
    t.details.push(format!("Compression : method {} ({})", main.method, match zip_methods::name(main.method) {
        Some(name) if zip_methods::can_unpack(main.method) => name,
        _ => "unsupported - verified by check bytes only",
    }));
    t.details.push(format!("CRC32       : {:08x}", main.crc));
    let unpacked = main.method != METHOD_STORED && zip_methods::can_unpack(main.method);
    if !unpacked && known_pick.is_none() {
        t.details.push(if main.usize == 0 {
            "Verification: very weak - every encrypted file is empty; many wrong passwords will match".into()
        } else {
            "Verification: weak - no compressed file to unpack; some wrong passwords will match (listed as possible)".into()
        });
    }
    t.details.push(format!(
        "Check bytes : {} (from {} files)",
        files.iter().map(|f| format!("{:02x}", f.check_byte)).collect::<Vec<_>>().join(" "),
        files.len()
    ));
    if helps {
        t.describe_known(known.len(), known_pick.map(|(e, s)| (e.name.as_str(), s)), opts);
    }
    t.zipcrypto_attack = attack_plan(data, &mut t, enc, &known)?;
    t.hash = Some(pkzip2_hash(data, main, &files[0].data)?);
    t.hashcat_mode = match main.method {
        METHOD_DEFLATED => Some(17200),
        METHOD_STORED => Some(17210),
        _ => None,
    };
    t.kind = Some(Kind::ZipCrypto { files });
    Ok(t)
}

/// The zip2john-style hash of the test file.
fn pkzip2_hash(entry_data: &mut EntryData, main: &ZipEntry, data: &[u8]) -> R<String> {
    let data_rel = entry_data.local_header_len(main)?;
    Ok(format!(
        "$pkzip2$1*1*2*0*{:x}*{:x}*{:08x}*{:x}*{:x}*{:x}*{:x}*{:04x}*{:04x}*{}*$/pkzip2$",
        main.csize,
        main.usize,
        main.crc,
        main.lho,
        data_rel,
        main.method,
        data.len(),
        main.crc >> 16,
        main.time,
        hex(data)
    ))
}

/// A file type with enough known bytes for the known-plaintext attack (build.rs marks them).
fn attack_plan(data: &mut EntryData, t: &mut Target, enc: &[&ZipEntry], known: &[(&ZipEntry, &'static Signature)]) -> R<Option<AttackPlan>> {
    let best = known
        .iter()
        .filter(|(e, s)| s.attack && e.usize >= s.min_size() && e.csize <= MAX_TEST_FILE)
        .max_by_key(|(e, s)| (s.known_bytes(e.usize).len(), std::cmp::Reverse(e.csize)));
    let Some(&(e, s)) = best else {
        let stored = enc.iter().filter(|e| e.method == METHOD_STORED && e.usize > 0).count();
        t.details.push(format!(
            "Attack      : decrypting without the password is not possible - it needs a file stored without \
             compression ({stored} here) of a type with 12+ known bytes ({}...)",
            signatures::attack_extensions().join(", ")
        ));
        return Ok(None);
    };
    t.details.push(format!("Attack      : {} ({}) allows decrypting without the password", e.name, s.name));
    Ok(Some(AttackPlan { file: e.name.clone(), signature: s, data: data.read(e, e.csize)?, check_byte: e.check_byte(), size: e.usize }))
}

/// A ZipCrypto file whose known bytes are enough for the known-plaintext attack.
pub struct AttackPlan {
    pub file: String,
    pub signature: &'static Signature,
    /// The file's encrypted stream, its 12-byte encryption header included.
    pub data: Vec<u8>,
    pub check_byte: u8,
    /// The file's uncompressed (= stored) size.
    pub size: u64,
}

impl AttackPlan {
    /// Every known plaintext byte, by position in the encrypted stream: the
    /// check byte (the header's last byte) and the file type's known bytes.
    fn known_positions(&self) -> Vec<(usize, u8)> {
        let header = zipcrypto_attack::HEADER_LEN;
        let mut known = vec![(header - 1, self.check_byte)];
        known.extend(self.signature.known_bytes(self.size).into_iter().map(|(o, b)| (header + o as usize, b)));
        known
    }

    /// The longest run of known bytes drives the attack; the others check it,
    /// ordered outwards from the run as the attack walks the stream.
    pub fn known(&self) -> zipcrypto_attack::Known<'_> {
        let known = self.known_positions();
        let (mut best, mut run_start) = ((0, 0), 0);
        for i in 0..known.len() {
            if i > 0 && known[i].0 != known[i - 1].0 + 1 {
                run_start = i;
            }
            if i + 1 - run_start > best.1 - best.0 {
                best = (run_start, i + 1);
            }
        }
        let run = &known[best.0..best.1];
        let mut extra: Vec<(usize, u8)> = known[..best.0].iter().rev().copied().collect();
        extra.extend_from_slice(&known[best.1..]);
        zipcrypto_attack::Known { cipher: &self.data, offset: run[0].0, plain: run.iter().map(|&(_, b)| b).collect(), extra }
    }
}
