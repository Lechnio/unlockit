// Author: Lechnio (https://github.com/Lechnio)
//! RAR 1.5 - 4.x: the encrypted end of archive (-hp) or one encrypted file.

use super::rar_check::{IN_MEMORY, OldCipher, RarData, RarOld, RestOfFile};
use super::{Kind, Options, R, Rd, Target, hex, le16, le32};
use crate::signatures::{self, Signature};

pub(super) const SIGNATURE: &[u8] = b"Rar!\x1a\x07\x00";

const MAIN_HEADER: u8 = 0x73;
const FILE_HEADER: u8 = 0x74;
const END_HEADER: u8 = 0x7B;
const MAIN_PASSWORD: u16 = 0x0080;
const FILE_ENCRYPTED: u16 = 0x0004;
const FILE_SOLID: u16 = 0x0010;
const FILE_DIRECTORY: u16 = 0x00E0;
const FILE_LARGE: u16 = 0x0100;
const FILE_SALT: u16 = 0x0400;
const LONG_BLOCK: u16 = 0x8000;
const METHOD_STORE: u8 = 0x30;
/// The encrypted end-of-archive block of a -hp archive: salt (8) + 16 bytes.
const HP_TAIL_LEN: u64 = 24;

const RAR3_AES: &str = "RAR 3.x/4.x: AES-128 (CBC), key: SHA-1 × 262 144";

/// An encrypted file from the archive's file headers.
struct EncryptedFile {
    name: String,
    unp_ver: u8,
    method: u8,
    crc: u32,
    pack: u64,
    unp: u64,
    salt: Option<[u8; 8]>,
    data_off: u64,
    /// Continues the previous file's compression (a solid archive).
    solid: bool,
}

impl EncryptedFile {
    fn is_stored(&self) -> bool {
        self.method == METHOD_STORE
    }

    fn cipher(&self) -> Option<OldCipher> {
        match self.unp_ver {
            29.. => None,
            20.. => Some(OldCipher::Rar20),
            _ => Some(OldCipher::Rar15),
        }
    }

    /// Why a password cannot be checked on this file, or `None` if it can.
    fn unsupported(&self) -> Option<&'static str> {
        if self.unp == 0 {
            return Some("the file is empty");
        }
        if self.cipher().is_none() && self.salt.is_none() {
            return Some("no salt in the file header - unsupported variant");
        }
        if self.is_stored() {
            return (self.pack < self.unp).then_some("the stored file is shorter than its size");
        }
        if self.cipher().is_some() {
            return Some("RAR 1.5/2.0 compression is not supported (only stored files of the old ciphers)");
        }
        if !matches!(self.unp_ver, 29 | 36) {
            return Some("unknown RAR compression version");
        }
        self.solid.then_some("a solid archive's file can be unpacked only after the files before it")
    }

    /// A rough cost of checking one candidate on this file: a stored file is
    /// decrypted whole (for its CRC); almost every wrong key fails a
    /// compressed file's first blocks, but some decode on for a while.
    fn cost(&self) -> u64 {
        if self.is_stored() { self.pack } else { (32 << 10) + self.pack / 8 }
    }
}

pub(super) fn analyze(rd: &mut Rd, start: u64, opts: Options) -> R<Target> {
    let pos = start + SIGNATURE.len() as u64;
    let mh = rd.at(pos, 7)?;
    if mh[2] != MAIN_HEADER {
        return Err("unrecognized RAR archive header".into());
    }
    if le16(&mh, 3) & MAIN_PASSWORD != 0 {
        return encrypted_headers(rd);
    }
    let files = encrypted_files(rd, pos + le16(&mh, 5) as u64)?;
    if files.is_empty() {
        return Ok(Target::plain("RAR4"));
    }
    encrypted_file(rd, &files, opts)
}

/// Headers encrypted (-hp): the test block is the encrypted end of the archive.
fn encrypted_headers(rd: &mut Rd) -> R<Target> {
    if rd.len < HP_TAIL_LEN {
        return Err("corrupted archive (too short)".into());
    }
    let tail = rd.at(rd.len - HP_TAIL_LEN, HP_TAIL_LEN as usize)?;
    let (salt, enc) = (&tail[..8], &tail[8..]);
    let mut t = Target::new("RAR4", RAR3_AES);
    t.details.push("Scope       : headers and file names encrypted (-hp)".into());
    t.details.push(format!("Salt        : {}", hex(salt)));
    t.details.push(format!("Test block  : {} (encrypted end of archive)", hex(enc)));
    t.hash = Some(format!("$RAR3$*0*{}*{}", hex(salt), hex(enc)));
    t.hashcat_mode = Some(12500);
    t.kind = Some(Kind::Rar3Hp { salt: salt.try_into().unwrap(), enc: enc.try_into().unwrap() });
    Ok(t)
}

/// The encrypted (non-directory) files, walking the blocks from `pos`.
fn encrypted_files(rd: &mut Rd, mut pos: u64) -> R<Vec<EncryptedFile>> {
    let mut files = vec![];
    while pos + 7 <= rd.len {
        let b = rd.at(pos, 7)?;
        let (htype, hflags, hsize) = (b[2], le16(&b, 3), le16(&b, 5) as u64);
        if hsize < 7 {
            break;
        }
        let mut add = 0u64;
        if htype == FILE_HEADER {
            let h = rd.at(pos, hsize as usize)?;
            if h.len() < 32 {
                break;
            }
            add = le32(&h, 7) as u64;
            let mut unp = le32(&h, 11) as u64;
            let mut np = 32;
            if hflags & FILE_LARGE != 0 {
                add |= (le32(&h, 32) as u64) << 32;
                unp |= (le32(&h, 36) as u64) << 32;
                np = 40;
            }
            let nl = le16(&h, 26) as usize;
            let is_dir = hflags & FILE_DIRECTORY == FILE_DIRECTORY;
            if hflags & FILE_ENCRYPTED != 0 && !is_dir {
                let raw = h.get(np..np + nl).unwrap_or(b"?");
                let name = String::from_utf8_lossy(raw.split(|&c| c == 0).next().unwrap_or(raw)).to_string();
                let salt = if hflags & FILE_SALT != 0 { h.get(np + nl..np + nl + 8).map(|s| s.try_into().unwrap()) } else { None };
                let solid = hflags & FILE_SOLID != 0;
                files.push(EncryptedFile { name, unp_ver: h[24], method: h[25], crc: le32(&h, 16), pack: add, unp, salt, data_off: pos + hsize, solid });
            }
        } else if hflags & LONG_BLOCK != 0 {
            add = le32(&rd.at(pos + 7, 4)?, 0) as u64;
        }
        if htype == END_HEADER {
            break;
        }
        pos += hsize + add;
    }
    Ok(files)
}

fn version_name(v: u8) -> String {
    match v {
        29.. => RAR3_AES.into(),
        20.. => "RAR 2.0: custom block cipher".into(),
        _ => "RAR 1.5: custom, weak cipher".into(),
    }
}

/// Only file contents encrypted: one file is picked to test passwords on.
fn encrypted_file(rd: &mut Rd, files: &[EncryptedFile], opts: Options) -> R<Target> {
    // stored files of a recognised type: their first bytes are known
    let known: Vec<(&EncryptedFile, &Signature)> = files
        .iter()
        .filter(|f| f.is_stored() && f.unsupported().is_none() && f.pack >= 16)
        .filter_map(|f| Some((f, signatures::for_name(&f.name)?)))
        .filter(|(f, s)| f.unp >= s.known_prefix().len() as u64)
        .collect();
    let known_pick = opts.trust_extensions.then(|| known.iter().max_by_key(|(f, s)| (s.known_prefix().len(), std::cmp::Reverse(f.pack)))).flatten();

    // The cheapest file to verify by its CRC; the old ciphers' key setup is far
    // cheaper than RAR 3.x's KDF, so a file under one of them goes first.
    let checkable = files.iter().filter(|f| f.unsupported().is_none());
    let pick = known_pick
        .map(|&(f, _)| f)
        .or_else(|| checkable.min_by_key(|f| (f.cipher().is_none(), f.cost())))
        .unwrap_or_else(|| files.iter().min_by_key(|f| f.pack).unwrap());
    let mut t = Target::new("RAR4", version_name(pick.unp_ver));
    t.details.push("Scope       : only file contents encrypted (names in clear)".into());
    t.details.push(format!(
        "Test file   : {} ({} B packed, {} B, method 0x{:02x}{}), encrypted files: {}",
        pick.name,
        pick.pack,
        pick.unp,
        pick.method,
        if pick.is_stored() { " = no compression" } else { "" },
        files.len()
    ));
    if let Some(reason) = pick.unsupported() {
        t.note = Some(format!("{reason} - no encrypted file can be checked"));
        return Ok(t);
    }
    let in_memory = pick.pack.min(IN_MEMORY);
    let data = rd.at(pick.data_off, in_memory as usize)?;
    let rest = (pick.pack > in_memory).then(|| RestOfFile { path: rd.path.clone(), offset: pick.data_off + in_memory, len: pick.pack - in_memory });
    if !pick.is_stored() {
        t.details.push("Compression : RAR 2.9 (LZ / PPMd) - wrong keys fail on the first blocks, a match is unpacked for its CRC".into());
    }
    if rest.is_some() {
        let who = if pick.is_stored() && known_pick.is_none() { "every candidate" } else { "a candidate that passes the first checks" };
        t.details.push(format!("Large file  : the first 64 MB are kept in memory, the rest is read from the archive for {who}"));
    }
    if let (None, Some(salt)) = (pick.cipher(), pick.salt) {
        t.details.push(format!("Salt        : {}", hex(&salt)));
    }
    t.details.push(format!("CRC32       : {:08x}", pick.crc));
    t.describe_known(known.len(), known_pick.map(|&(f, s)| (f.name.as_str(), s)), opts);
    let known_start = known_pick.map(|(_, s)| s.known_prefix()).unwrap_or_default();

    let Some(salt) = pick.salt.filter(|_| pick.cipher().is_none()) else {
        // RAR 1.5 / 2.0: no hash format, the CPU checks passwords directly
        let cipher = pick.cipher().unwrap();
        t.kind = Some(Kind::RarOld(Box::new(RarOld { cipher, data, rest, crc: pick.crc, unp_size: pick.unp, known_start })));
        return Ok(t);
    };
    if rest.is_none() {
        t.hash = Some(format!(
            "$RAR3$*1*{}*{}*{}*{}*1*{}*{:02x}",
            // the CRC as its bytes appear in the file (little-endian), as rar2john writes it
            hex(&salt),
            hex(&pick.crc.to_le_bytes()),
            pick.pack,
            pick.unp,
            hex(&data),
            pick.method
        ));
        t.hashcat_mode = Some(if pick.is_stored() { 23700 } else { 23800 });
    }
    let file = RarData { compressed: !pick.is_stored(), rest };
    t.kind = Some(Kind::Rar3File { salt, data, crc: pick.crc, unp_size: pick.unp, known_start, file });
    Ok(t)
}

#[cfg(test)]
pub(crate) mod tests {
    //! Synthetic RAR 4 archives: the container written here, the data made by
    //! the tests' own RAR 2.9 encoder (`unpack29::tests`) and ciphers.

    use super::*;
    use crate::archive::rar_check::tests::encrypt_old;
    use crate::archive::unpack29::tests::{compress_lz, compress_ppm};
    use aes::cipher::{BlockEncrypt, KeyInit};

    #[derive(Clone, Copy, PartialEq)]
    pub enum How {
        Stored,
        Lz,
        Ppm,
        Old(OldCipher),
    }

    pub struct TestFile<'a> {
        pub name: &'a str,
        pub plain: &'a [u8],
        pub how: How,
    }

    fn header(htype: u8, flags: u16, body: &[u8]) -> Vec<u8> {
        let mut h = vec![htype];
        h.extend(flags.to_le_bytes());
        h.extend((7 + body.len() as u16).to_le_bytes());
        h.extend_from_slice(body);
        let crc = (crc32fast::hash(&h) & 0xFFFF) as u16;
        [crc.to_le_bytes().to_vec(), h].concat()
    }

    fn aes_encrypt(pw: &[u8], salt: &[u8; 8], plain: &[u8]) -> Vec<u8> {
        let (key, iv) = crate::kdf::rar3_kdf(pw, salt);
        let cipher = aes::Aes128::new(&key.into());
        let mut data = plain.to_vec();
        data.resize(plain.len().div_ceil(16) * 16, 0);
        let mut prev = iv;
        for c in data.as_chunks_mut::<16>().0 {
            c.iter_mut().zip(prev).for_each(|(b, p)| *b ^= p);
            cipher.encrypt_block(aes::Block::from_mut_slice(c));
            prev = *c;
        }
        data
    }

    /// A RAR 4 archive of `files`, each encrypted with `pw`.
    pub fn archive(files: &[TestFile], pw: &[u8]) -> Vec<u8> {
        let mut out = SIGNATURE.to_vec();
        out.extend(header(MAIN_HEADER, 0, &[0; 6]));
        for (i, f) in files.iter().enumerate() {
            let salt = [i as u8 + 1; 8];
            let (unp_ver, method, packed) = match f.how {
                How::Stored => (29, METHOD_STORE, aes_encrypt(pw, &salt, f.plain)),
                How::Lz => (29, 0x33, aes_encrypt(pw, &salt, &compress_lz(f.plain))),
                How::Ppm => (29, 0x35, aes_encrypt(pw, &salt, &compress_ppm(f.plain, 6, 1))),
                How::Old(c) => (if c == OldCipher::Rar15 { 15 } else { 20 }, METHOD_STORE, encrypt_old(c, pw, f.plain)),
            };
            let aes = !matches!(f.how, How::Old(_));
            let mut body = vec![];
            body.extend((packed.len() as u32).to_le_bytes());
            body.extend((f.plain.len() as u32).to_le_bytes());
            body.push(2); // host OS: Windows
            body.extend(crc32fast::hash(f.plain).to_le_bytes());
            body.extend(0x5A21_0000u32.to_le_bytes()); // DOS time
            body.push(unp_ver);
            body.push(method);
            body.extend((f.name.len() as u16).to_le_bytes());
            body.extend(0x20u32.to_le_bytes());
            body.extend_from_slice(f.name.as_bytes());
            let mut flags = LONG_BLOCK | FILE_ENCRYPTED | 0x0040;
            if aes {
                body.extend(salt);
                flags |= FILE_SALT;
            }
            out.extend(header(FILE_HEADER, flags, &body));
            out.extend(packed);
        }
        out.extend(header(END_HEADER, 0x4000, &[]));
        out
    }

    /// The analysis of `archive(files, pw)`, written to a temporary file.
    pub fn target(files: &[TestFile], pw: &[u8]) -> Target {
        let dir = std::env::temp_dir().join(format!("unlockit-rar4-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.rar");
        std::fs::write(&path, archive(files, pw)).unwrap();
        let t = crate::archive::analyze(&path, Options { trust_extensions: true });
        std::fs::remove_dir_all(&dir).unwrap();
        t.unwrap()
    }

    pub fn text(n: usize) -> Vec<u8> {
        crate::archive::unpack29::tests::sample(n)
    }

    #[test]
    fn compressed_files_are_checked() {
        let plain = text(20_000);
        for how in [How::Lz, How::Ppm] {
            let t = target(&[TestFile { name: "notes.txt", plain: &plain, how }], b"dcba");
            assert!(t.note.is_none(), "{:?}", t.note);
            assert_eq!(t.hashcat_mode, Some(23800));
            let kind = t.kind.unwrap();
            assert!(crate::check::check(&kind, b"dcba"));
            assert!(!crate::check::check(&kind, b"dcbb"));
        }
    }

    #[test]
    fn old_ciphers_are_checked_on_stored_files() {
        let plain = text(3000);
        for c in [OldCipher::Rar15, OldCipher::Rar20] {
            let t = target(&[TestFile { name: "a.txt", plain: &plain, how: How::Old(c) }], b"dcba");
            assert!(t.note.is_none(), "{:?}", t.note);
            let kind = t.kind.unwrap();
            assert!(matches!(kind, Kind::RarOld(_)));
            assert!(crate::check::check(&kind, b"dcba"));
            assert!(!crate::check::check(&kind, b"abcd"));
        }
    }

    #[test]
    fn the_cheapest_file_is_tested() {
        let (small, big) = (text(500), text(200_000));
        // a small stored file beats a compressed one
        let t = target(
            &[TestFile { name: "big.txt", plain: &big, how: How::Lz }, TestFile { name: "small.txt", plain: &small, how: How::Stored }],
            b"x",
        );
        assert!(t.details.iter().any(|d| d.contains("small.txt")), "{:?}", t.details);
        // a large stored file loses to a small compressed one
        let t = target(
            &[TestFile { name: "big.bin", plain: &big, how: How::Stored }, TestFile { name: "small.txt", plain: &small, how: How::Ppm }],
            b"x",
        );
        assert!(t.details.iter().any(|d| d.contains("small.txt")), "{:?}", t.details);
        assert!(matches!(t.kind, Some(Kind::Rar3File { file: RarData { compressed: true, .. }, .. })));
    }

    /// What the CPU spends on one wrong key from the GPU (the RAR 3.x key
    /// derivation excluded): `cargo test --release wrong_key_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn wrong_key_cost() {
        for (how, n) in [(How::Lz, 20_000), (How::Ppm, 20_000), (How::Ppm, 1_000_000), (How::Stored, 20_000)] {
            let plain = text(n);
            let kind = target(&[TestFile { name: "t.txt", plain: &plain, how }], b"x").kind.unwrap();
            let keys = 20_000u32;
            let t = std::time::Instant::now();
            let mut hits = 0;
            for i in 0..keys {
                let h = crc32fast::hash(&i.to_le_bytes()).to_le_bytes();
                let key: [u8; 16] = [h, h, h, h].concat().try_into().unwrap();
                hits += crate::check::rar3_key_matches(&kind, &key, &key) as u32;
            }
            let per = t.elapsed().as_secs_f64() / keys as f64 * 1e6;
            println!("{:>8} B {:?}: {per:.2} us per wrong key, {hits} hits", n, matches!(how, How::Ppm));
        }
    }

    #[test]
    fn rest_of_a_large_file_is_read_from_the_archive() {
        // the AES path with the file's data split between memory and disk
        let plain = text(50_000);
        let salt = [9u8; 8];
        let enc = aes_encrypt(b"pw", &salt, &compress_lz(&plain));
        let dir = std::env::temp_dir().join(format!("unlockit-rar4-rest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rest.bin");
        std::fs::write(&path, [vec![0u8; 7], enc[512..].to_vec()].concat()).unwrap();
        let rest = Some(RestOfFile { path, offset: 7, len: (enc.len() - 512) as u64 });
        let file = RarData { compressed: true, rest };
        let kind = Kind::Rar3File { salt, data: enc[..512].to_vec(), crc: crc32fast::hash(&plain), unp_size: plain.len() as u64, known_start: vec![], file };
        assert!(crate::check::check(&kind, b"pw"));
        assert!(!crate::check::check(&kind, b"pv"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
