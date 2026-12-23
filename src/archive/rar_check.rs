// Author: Lechnio (https://github.com/Lechnio)
//! Checking a key or password on one encrypted RAR 1.5 - 4.x file: the file
//! is decrypted as a stream (its start from memory, the rest read from the
//! archive), unpacked if it is compressed (RAR 2.9), and its CRC-32 compared.
//!
//! - RAR 3.x/4.x (unp_ver 29/36): AES-128-CBC; the key comes from the slow
//!   KDF, on the GPU or in `check.rs`. A compressed file is decrypted as the
//!   decoder asks for it: a wrong key whose data looks like LZ fails on its
//!   Huffman tables within the first blocks; one that looks like PPM decodes
//!   on until the model fails, typically after a few thousand symbols.
//! - RAR 2.0 (unp_ver 20/26): a 32-round block cipher with a password-shuffled S-box.
//! - RAR 1.5 (unp_ver 15): a 16-bit stream cipher.
//!
//! The old ciphers are checked on stored files only: RAR 1.5/2.0 compression is not implemented.

use super::unpack29::{self, Source};
use crate::check::CRC_TABLE;
use aes::cipher::{BlockDecrypt, KeyInit};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

/// How much of a test file is kept in memory; the rest is read from the archive when needed.
pub(super) const IN_MEMORY: u64 = 64 << 20;

/// The part of a test file that is not in memory.
#[derive(Clone)]
pub struct RestOfFile {
    pub path: PathBuf,
    pub offset: u64,
    pub len: u64,
}

/// `Kind::Rar3File`'s test file: compressed (RAR 2.9) or stored, and where
/// the rest of its data is when `data` holds only its start.
#[derive(Clone, Default)]
pub struct RarData {
    pub compressed: bool,
    pub rest: Option<RestOfFile>,
}

/// The encrypted bytes in order: the start in memory, then the rest from the archive.
struct Encrypted<'a> {
    mem: &'a [u8],
    /// The rest, until the archive is opened for it (only once the start is used up).
    rest: Option<&'a RestOfFile>,
    file: Option<(File, u64)>,
}

impl<'a> Encrypted<'a> {
    fn new(mem: &'a [u8], rest: &'a Option<RestOfFile>) -> Self {
        Encrypted { mem, rest: rest.as_ref(), file: None }
    }

    /// Appends up to `n` bytes (a multiple of 16 unless at the end) to `out`; false at the end.
    fn read(&mut self, n: usize, out: &mut Vec<u8>) -> bool {
        if !self.mem.is_empty() {
            let take = n.min(self.mem.len());
            out.extend_from_slice(&self.mem[..take]);
            self.mem = &self.mem[take..];
            return true;
        }
        if let Some(r) = self.rest.take() {
            // a missing rest (the archive is gone or unreadable) just ends the data: the CRC fails
            self.file = File::open(&r.path).and_then(|mut f| f.seek(SeekFrom::Start(r.offset)).map(|_| (f, r.len))).ok();
        }
        let Some((f, left)) = &mut self.file else { return false };
        let take = (n as u64).min(*left) as usize;
        if take == 0 {
            return false;
        }
        let at = out.len();
        out.resize(at + take, 0);
        if f.read_exact(&mut out[at..]).is_err() {
            out.truncate(at);
            self.file = None;
            return false;
        }
        *left -= take as u64;
        true
    }
}

/// A cipher decrypting the file in place, piece by piece (pieces are multiples of `BLOCK`).
trait Decrypt {
    const BLOCK: usize = 16;
    fn decrypt(&mut self, data: &mut [u8]);
}

struct AesCbc {
    cipher: aes::Aes128,
    prev: [u8; 16],
}

impl Decrypt for AesCbc {
    fn decrypt(&mut self, data: &mut [u8]) {
        for c in data.as_chunks_mut::<16>().0 {
            let ct = *c;
            let block = aes::Block::from_mut_slice(c);
            self.cipher.decrypt_block(block);
            block.iter_mut().zip(self.prev).for_each(|(b, p)| *b ^= p);
            self.prev = ct;
        }
    }
}

/// The decrypted file as a `Source`, in pieces that start small and grow
/// (a wrong key usually fails within the first).
struct Plain<'a, D> {
    enc: Encrypted<'a>,
    cipher: D,
    chunk: usize,
}

impl<D: Decrypt> Source for Plain<'_, D> {
    fn fill(&mut self, out: &mut Vec<u8>) -> bool {
        let at = out.len();
        if !self.enc.read(self.chunk, out) {
            return false;
        }
        let whole = (out.len() - at) / D::BLOCK * D::BLOCK;
        out.truncate(at + whole); // a torn last block (a damaged archive) is dropped
        self.cipher.decrypt(&mut out[at..]);
        self.chunk = (self.chunk * 4).min(1 << 20);
        whole > 0
    }
}

/// CRC-32 of the first `unp_size` bytes of a stored file.
fn stored_crc(mut src: impl Source, unp_size: u64) -> Option<u32> {
    let (mut hasher, mut left, mut buf) = (crc32fast::Hasher::new(), unp_size, vec![]);
    while left > 0 {
        buf.clear();
        if !src.fill(&mut buf) {
            return None;
        }
        let take = (buf.len() as u64).min(left) as usize;
        hasher.update(&buf[..take]);
        left -= take as u64;
    }
    Some(hasher.finalize())
}

/// The RAR 3.x/4.x check that follows the key derivation.
pub fn rar3_file_matches(key: &[u8; 16], iv: &[u8; 16], data: &[u8], file: &RarData, crc: u32, unp_size: u64) -> bool {
    let cipher = aes::Aes128::new(&(*key).into());
    // small first pieces: a wrong key mostly fails a compressed file within its first blocks
    let src = |chunk| Plain { enc: Encrypted::new(data, &file.rest), cipher: AesCbc { cipher: cipher.clone(), prev: *iv }, chunk };
    let got = if file.compressed { unpack29::unpack_crc(|| src(64), unp_size) } else { stored_crc(src(4096), unp_size) };
    got == Some(crc)
}

// ------------------------------------------------------------------ RAR 1.5 and 2.0

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum OldCipher {
    Rar15,
    Rar20,
}

/// A stored file encrypted with an old RAR cipher: the password is checked by the file's CRC.
pub struct RarOld {
    pub cipher: OldCipher,
    pub data: Vec<u8>,
    pub rest: Option<RestOfFile>,
    pub crc: u32,
    pub unp_size: u64,
    /// The header the file is assumed to start with (see `Options`).
    pub known_start: Vec<u8>,
}

impl RarOld {
    pub fn check(&self, pw: &[u8]) -> bool {
        match self.cipher {
            OldCipher::Rar15 => self.matches(Rar15::new(pw)),
            OldCipher::Rar20 => self.matches(Rar20::new(pw)),
        }
    }

    fn matches(&self, cipher: impl Decrypt + Clone) -> bool {
        if !self.known_start.is_empty() {
            let mut head = self.data[..self.data.len().min(16)].to_vec();
            cipher.clone().decrypt(&mut head);
            if !head.starts_with(&self.known_start) {
                return false;
            }
        }
        let src = Plain { enc: Encrypted::new(&self.data, &self.rest), cipher, chunk: 4096 };
        stored_crc(src, self.unp_size) == Some(self.crc)
    }
}

/// The RAR 1.5 cipher: four 16-bit keys from the password, a keystream byte per data byte.
#[derive(Clone)]
struct Rar15([u16; 4]);

impl Rar15 {
    fn new(pw: &[u8]) -> Self {
        let crc = !crc32fast::hash(pw);
        let mut k = [crc as u16, (crc >> 16) as u16, 0, 0];
        for &p in pw {
            let t = CRC_TABLE[p as usize];
            k[2] ^= (p as u32 ^ t) as u16;
            k[3] = k[3].wrapping_add((p as u32 + (t >> 16)) as u16);
        }
        Rar15(k)
    }
}

impl Decrypt for Rar15 {
    const BLOCK: usize = 1;
    fn decrypt(&mut self, data: &mut [u8]) {
        let k = &mut self.0;
        for b in data {
            k[0] = k[0].wrapping_add(0x1234);
            let t = CRC_TABLE[((k[0] & 0x1FE) >> 1) as usize];
            k[1] ^= t as u16;
            k[2] = k[2].wrapping_sub((t >> 16) as u16);
            k[0] ^= k[2];
            k[3] = k[3].rotate_right(1) ^ k[1];
            k[3] = k[3].rotate_right(1);
            k[0] ^= k[3];
            *b ^= (k[0] >> 8) as u8;
        }
    }
}

/// The RAR 2.0 cipher: 16-byte blocks, 32 rounds over a substitution table
/// shuffled by the password; after each block the keys absorb its ciphertext.
#[derive(Clone)]
struct Rar20 {
    keys: [u32; 4],
    subst: [u8; 256],
}

const RAR20_SUBST: [u8; 256] = [
    215, 19, 149, 35, 73, 197, 192, 205, 249, 28, 16, 119, 48, 221, 2, 42, 232, 1, 177, 233, 14, 88, 219, 25, 223, 195, 244, 90, 87, 239, 153, 137,
    255, 199, 147, 70, 92, 66, 246, 13, 216, 40, 62, 29, 217, 230, 86, 6, 71, 24, 171, 196, 101, 113, 218, 123, 93, 91, 163, 178, 202, 67, 44, 235,
    107, 250, 75, 234, 49, 167, 125, 211, 83, 114, 157, 144, 32, 193, 143, 36, 158, 124, 247, 187, 89, 214, 141, 47, 121, 228, 61, 130, 213, 194, 174,
    251, 97, 110, 54, 229, 115, 57, 152, 94, 105, 243, 212, 55, 209, 245, 63, 11, 164, 200, 31, 156, 81, 176, 227, 21, 76, 99, 139, 188, 127, 17,
    248, 51, 207, 120, 189, 210, 8, 226, 41, 72, 183, 203, 135, 165, 166, 60, 98, 7, 122, 38, 155, 170, 69, 172, 252, 238, 39, 134, 59, 128, 236,
    27, 240, 80, 131, 3, 85, 206, 145, 79, 154, 142, 159, 220, 201, 133, 74, 64, 20, 129, 224, 185, 138, 103, 173, 182, 43, 34, 254, 82, 198, 151,
    231, 180, 58, 10, 118, 26, 102, 12, 50, 132, 22, 191, 136, 111, 162, 179, 45, 4, 148, 108, 161, 56, 78, 126, 242, 222, 15, 175, 146, 23, 33,
    241, 181, 190, 77, 225, 0, 46, 169, 186, 68, 95, 237, 65, 53, 208, 253, 168, 9, 18, 100, 52, 116, 184, 160, 96, 109, 37, 30, 106, 140, 104,
    150, 5, 204, 117, 112, 84,
];

impl Rar20 {
    fn new(pw: &[u8]) -> Self {
        let mut psw = [0u8; 128];
        let len = pw.len().min(127);
        psw[..len].copy_from_slice(&pw[..len]);
        let mut c = Rar20 { keys: [0xD3A3_B879, 0x3F6D_12F7, 0x7515_A235, 0xA4E7_F123], subst: RAR20_SUBST };
        for j in 0..256u32 {
            for i in (0..len).step_by(2) {
                let mut n1 = CRC_TABLE[(psw[i] as u32).wrapping_sub(j) as usize & 0xFF] as u8;
                let n2 = CRC_TABLE[(psw[i + 1] as u32).wrapping_add(j) as usize & 0xFF] as u8;
                let mut k = 1usize;
                while n1 != n2 {
                    c.subst.swap(n1 as usize, (n1 as usize + i + k) & 0xFF);
                    n1 = n1.wrapping_add(1);
                    k += 1;
                }
            }
        }
        for block in psw[..len.div_ceil(16) * 16].as_chunks_mut::<16>().0 {
            c.crypt_block(block, true);
        }
        c
    }

    fn subst_long(&self, t: u32) -> u32 {
        u32::from_le_bytes(t.to_le_bytes().map(|b| self.subst[b as usize]))
    }

    fn crypt_block(&mut self, buf: &mut [u8; 16], encrypt: bool) {
        let word = |i: usize| u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap());
        let (mut a, mut b, mut c, mut d) = (word(0) ^ self.keys[0], word(1) ^ self.keys[1], word(2) ^ self.keys[2], word(3) ^ self.keys[3]);
        let input = *buf;
        for i in 0..32 {
            let key = self.keys[if encrypt { i } else { 31 - i } & 3];
            let ta = a ^ self.subst_long(c.wrapping_add(d.rotate_left(11)) ^ key);
            let tb = b ^ self.subst_long((d ^ c.rotate_left(17)).wrapping_add(key));
            (a, b, c, d) = (c, d, ta, tb);
        }
        for (i, w) in [c ^ self.keys[0], d ^ self.keys[1], a ^ self.keys[2], b ^ self.keys[3]].into_iter().enumerate() {
            buf[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        let ct = if encrypt { *buf } else { input };
        for (i, &x) in ct.iter().enumerate() {
            self.keys[i & 3] ^= CRC_TABLE[x as usize];
        }
    }
}

impl Decrypt for Rar20 {
    fn decrypt(&mut self, data: &mut [u8]) {
        for block in data.as_chunks_mut::<16>().0 {
            self.crypt_block(block, false);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Encrypts a stored file with an old cipher (the tests' archives).
    pub fn encrypt_old(cipher: OldCipher, pw: &[u8], plain: &[u8]) -> Vec<u8> {
        match cipher {
            OldCipher::Rar15 => {
                let mut d = plain.to_vec();
                Rar15::new(pw).decrypt(&mut d); // a keystream XOR: its own inverse
                d
            }
            OldCipher::Rar20 => {
                let mut c = Rar20::new(pw);
                let mut d = plain.to_vec();
                d.resize(plain.len().div_ceil(16) * 16, 0);
                for block in d.as_chunks_mut::<16>().0 {
                    c.crypt_block(block, true);
                }
                d
            }
        }
    }

    #[test]
    fn rar20_table_is_a_permutation() {
        let mut seen = [false; 256];
        RAR20_SUBST.iter().for_each(|&b| seen[b as usize] = true);
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn rar20_block_roundtrip() {
        let plain: Vec<u8> = (0..100u8).collect();
        let enc = encrypt_old(OldCipher::Rar20, b"secret", &plain);
        let mut dec = enc.clone();
        Rar20::new(b"secret").decrypt(&mut dec);
        assert_eq!(&dec[..100], &plain[..]);
        let mut wrong = enc;
        Rar20::new(b"secreT").decrypt(&mut wrong);
        assert_ne!(&wrong[..100], &plain[..]);
    }

    #[test]
    fn old_ciphers_check_by_crc() {
        let plain = b"synthetic test file for the old RAR ciphers".repeat(30);
        for cipher in [OldCipher::Rar15, OldCipher::Rar20] {
            let old = RarOld {
                cipher,
                data: encrypt_old(cipher, b"abcd", &plain),
                rest: None,
                crc: crc32fast::hash(&plain),
                unp_size: plain.len() as u64,
                known_start: vec![],
            };
            assert!(old.check(b"abcd"), "{cipher:?}");
            assert!(!old.check(b"abce"), "{cipher:?}");
            assert!(!old.check(b""), "{cipher:?}");
        }
    }

    #[test]
    fn rest_of_file_is_streamed() {
        let plain: Vec<u8> = (0..10_000u32).map(|i| (i * 31 % 253) as u8).collect();
        let enc = encrypt_old(OldCipher::Rar20, b"pw", &plain);
        let dir = std::env::temp_dir().join(format!("unlockit-rar-rest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rest.bin");
        let mut file = vec![0xAAu8; 100];
        file.extend_from_slice(&enc[4096..]);
        std::fs::write(&path, &file).unwrap();
        let old = RarOld {
            cipher: OldCipher::Rar20,
            data: enc[..4096].to_vec(),
            rest: Some(RestOfFile { path: path.clone(), offset: 100, len: (enc.len() - 4096) as u64 }),
            crc: crc32fast::hash(&plain),
            unp_size: plain.len() as u64,
            known_start: vec![],
        };
        assert!(old.check(b"pw"));
        assert!(!old.check(b"px"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
