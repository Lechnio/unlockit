// Author: Lechnio (https://github.com/Lechnio)
//! Exact password checking on the CPU (also used to confirm hits from the GPU).

use crate::archive::{Kind, ZcFile};
use crate::kdf::{SHA1, SHA256, rar3_kdf, sevenzip_kdf};
use crate::sevenzip::SevenZip;
use aes::cipher::{BlockDecrypt, KeyInit};
use flate2::{Decompress, FlushDecompress, Status};
use hmac::{Hmac, Mac};
use sha1::Sha1;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Decrypted start of the RAR 3.x end-of-archive block (type 0x7B, flags 0x4000, size 7).
const RAR3_END_BLOCK: [u8; 7] = [0xc4, 0x3d, 0x7b, 0x00, 0x40, 0x07, 0x00];
const ZIP_AES_ITERATIONS: u32 = 1000;

/// How many passwords one CPU thread takes at once: roughly 0.1 s of work,
/// so that Ctrl+C is honoured quickly.
pub fn cpu_batch(kind: &Kind) -> u64 {
    match kind {
        Kind::Rar5 { .. } => 32,
        Kind::Rar3Hp { .. } | Kind::Rar3File { .. } => 4,
        Kind::ZipAes { .. } => 2048,
        Kind::ZipCrypto { .. } => 1 << 16,
        Kind::SevenZip(_) => 2,
        Kind::Pdf(p) => p.cpu_batch(),
        Kind::PdfKey(p) if p.r == 2 => 1 << 16,
        Kind::PdfKey(_) => 4096,
    }
}

/// A found candidate as shown to the user: the text of a password, or a file key in hex.
pub fn shown(kind: &Kind, found: &[u8]) -> String {
    match kind {
        Kind::PdfKey(_) => crate::archive::hex(found),
        _ => String::from_utf8_lossy(found).into_owned(),
    }
}

/// Does a match prove the password? A stored (or unknown-method) ZipCrypto
/// file without a known header is verified only by check bytes and CRC-32, about 40 bits, so in a
/// keyspace past ~10^12 wrong passwords match too. A 7z block whose CRC sits
/// behind a filter (such as BCJ) is verified by an exact unpack only.
pub fn match_is_conclusive(kind: &Kind) -> bool {
    match kind {
        // a known file header adds 24+ bits to the check byte and the CRC
        Kind::ZipCrypto { files } => files[0].method == 8 || !files[0].known_start.is_empty(),
        Kind::SevenZip(sz) => sz.crc.is_some(),
        _ => true,
    }
}

/// Matches a search could not confirm (see `match_is_conclusive`): the first
/// few are shown, all are counted, many are kept for the report at the end.
#[derive(Default)]
pub struct Possible {
    kept: Mutex<Vec<String>>,
    count: AtomicU64,
}

impl Possible {
    const SHOWN: u64 = 10;
    const KEPT: usize = 100_000;

    fn note(&self, pw: &[u8]) {
        let pw = String::from_utf8_lossy(pw).into_owned();
        let n = self.count.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= Self::SHOWN {
            crate::warn!("Possible password {pw:?} (this archive cannot fully confirm it, it could be a coincidence) - searching on");
        }
        if n == Self::SHOWN {
            crate::warn!("Further possible passwords are only counted; the full list is saved when the run ends");
        }
        let mut kept = self.kept.lock().unwrap();
        if kept.len() < Self::KEPT {
            kept.push(pw);
        }
    }

    /// The kept matches and how many there were in all.
    pub fn take(&self) -> (Vec<String>, u64) {
        (std::mem::take(&mut self.kept.lock().unwrap()), self.count.swap(0, Ordering::Relaxed))
    }
}

/// `check` for the search loops: true ends the search. An inconclusive match
/// is noted in `possible`, and the search goes on.
pub fn accept(kind: &Kind, pw: &[u8], possible: &Possible) -> bool {
    if !check(kind, pw) {
        return false;
    }
    if match_is_conclusive(kind) {
        return true;
    }
    possible.note(pw);
    false
}

pub fn check(kind: &Kind, pw: &[u8]) -> bool {
    match kind {
        Kind::Rar5 { salt, kdf, check } => rar5(pw, salt, *kdf, check),
        Kind::Rar3Hp { salt, .. } | Kind::Rar3File { salt, .. } => {
            let (key, iv) = rar3_kdf(pw, salt);
            rar3_key_matches(kind, &key, &iv)
        }
        Kind::ZipAes { salt, klen, verifier, enc, auth } => zip_aes(pw, salt, *klen, verifier, enc, auth),
        Kind::ZipCrypto { files } => zipcrypto(files, pw),
        Kind::SevenZip(sz) => sevenzip_key_matches(sz, &sevenzip_kdf(pw, &sz.salt, sz.cycles)),
        Kind::Pdf(p) => p.check(pw),
        Kind::PdfKey(p) => p.key_check(pw),
    }
}

/// RAR5 stores the derived key folded down to 8 bytes (XOR of its 32-bit words, pairwise).
fn rar5(pw: &[u8], salt: &[u8; 16], kdf: u8, check: &[u8; 8]) -> bool {
    let t = SHA256.pbkdf2_block(pw, salt, (1 << kdf) + 32, 1);
    let even = t[0] ^ t[2] ^ t[4] ^ t[6];
    let odd = t[1] ^ t[3] ^ t[5] ^ t[7];
    check[..4] == even.to_be_bytes() && check[4..] == odd.to_be_bytes()
}

/// The part of a RAR 3.x check that follows the (expensive) key derivation;
/// the GPU derives key and IV and leaves this to the CPU.
pub fn rar3_key_matches(kind: &Kind, key: &[u8; 16], iv: &[u8; 16]) -> bool {
    match kind {
        Kind::Rar3Hp { enc, .. } => {
            let mut block = aes::Block::from(*enc);
            aes::Aes128::new(&(*key).into()).decrypt_block(&mut block);
            block.iter().zip(iv).take(RAR3_END_BLOCK.len()).map(|(b, v)| b ^ v).eq(RAR3_END_BLOCK)
        }
        Kind::Rar3File { data, crc, unp_size, known_start, .. } => {
            starts_with_known(key, iv, data, known_start) && rar3_file(key, iv, data, *crc, *unp_size)
        }
        _ => false,
    }
}

/// The assumed file header (unless --false-extensions): the first AES block must begin with it.
fn starts_with_known(key: &[u8; 16], iv: &[u8; 16], data: &[u8], known: &[u8]) -> bool {
    if known.is_empty() {
        return true;
    }
    let Some(first) = data.get(..16) else { return false };
    let mut block = *aes::Block::from_slice(first);
    aes::Aes128::new(&(*key).into()).decrypt_block(&mut block);
    block.iter().zip(iv).zip(known).all(|((b, v), k)| b ^ v == *k)
}

fn rar3_file(key: &[u8; 16], iv: &[u8; 16], data: &[u8], crc: u32, unp_size: u64) -> bool {
    let ciphertext = data.as_chunks::<16>().0;
    let mut blocks: Vec<aes::Block> = ciphertext.iter().map(|&c| c.into()).collect();
    aes::Aes128::new(&(*key).into()).decrypt_blocks(&mut blocks);

    let mut remaining = unp_size as usize;
    let mut hasher = crc32fast::Hasher::new();
    let mut prev: &[u8] = iv;
    for (plain, cipher) in blocks.iter_mut().zip(ciphertext) {
        plain.iter_mut().zip(prev).for_each(|(p, c)| *p ^= c);
        let take = remaining.min(16);
        hasher.update(&plain[..take]);
        remaining -= take;
        prev = cipher;
    }
    hasher.finalize() == crc
}

/// The 2-byte verifier sits right after the two keys in the PBKDF2 output, so
/// only the one SHA-1 block holding it is derived first; the full key (and the
/// HMAC over the data) is computed only for the rare candidate that passes.
fn zip_aes(pw: &[u8], salt: &[u8], klen: usize, verifier: &[u8; 2], enc: &[u8], auth: &[u8; 10]) -> bool {
    const SHA1_LEN: usize = 20;
    let verifier_at = 2 * klen;
    let block = SHA1.pbkdf2_block(pw, salt, ZIP_AES_ITERATIONS, (verifier_at / SHA1_LEN + 1) as u32);
    let block = crate::kdf::words_to_bytes(&block);
    let at = verifier_at % SHA1_LEN;
    if block[at..at + 2] != verifier[..] {
        return false;
    }
    let mut dk = vec![0u8; verifier_at];
    pbkdf2::pbkdf2_hmac::<Sha1>(pw, salt, ZIP_AES_ITERATIONS, &mut dk);
    let mut mac = <Hmac<Sha1> as Mac>::new_from_slice(&dk[klen..]).unwrap();
    mac.update(enc);
    mac.finalize().into_bytes()[..10] == auth[..]
}

// ------------------------------------------------------------------ 7-Zip

/// The part of a 7z check that follows the (expensive) key derivation; the
/// GPU derives the key and leaves this to the CPU.
pub fn sevenzip_key_matches(sz: &SevenZip, key: &[u8; 32]) -> bool {
    let cipher = aes::Aes256::new(&(*key).into());
    if !padding_is_valid(sz, &cipher) {
        return false;
    }
    let mut input = CbcReader { cipher, prev: sz.iv, data: &sz.data, at: 0, left: sz.aes_out as usize, buf: vec![], pos: 0, chunk: 64 };
    let mut sink = CrcSink { hasher: crc32fast::Hasher::new(), written: 0, limit: sz.crc_len };
    let decoded = crate::sevenzip::decode(sz.codec, &mut input, sz.decoded, &mut sink);
    match sz.crc {
        Some(crc) => sink.written == sz.crc_len && sink.hasher.finalize() == crc,
        None => decoded.is_ok() && sink.written == sz.decoded,
    }
}

/// The rest of the last AES block is padding: zeros from 7-Zip itself,
/// PKCS#7-style from some other writers (hashcat's example). A cheap test of
/// the last block alone; anything else cannot be the right key.
fn padding_is_valid(sz: &SevenZip, cipher: &aes::Aes256) -> bool {
    let pad = sz.data.len().saturating_sub(sz.aes_out as usize);
    if pad == 0 || pad >= 16 || sz.data.len() < 16 {
        return true;
    }
    let n = sz.data.len();
    let mut block = *aes::Block::from_slice(&sz.data[n - 16..]);
    cipher.decrypt_block(&mut block);
    let prev = if n >= 32 { &sz.data[n - 32..n - 16] } else { &sz.iv[..] };
    let mut padding = block.iter().zip(prev).skip(16 - pad).map(|(b, p)| b ^ p);
    let first = padding.next().unwrap_or(0);
    (first == 0 || first as usize == pad) && padding.all(|b| b == first)
}

/// AES-256-CBC decryption on demand, in chunks that start small and grow.
struct CbcReader<'a> {
    cipher: aes::Aes256,
    prev: [u8; 16],
    data: &'a [u8],
    at: usize,
    /// Plaintext bytes still to deliver (the padding is never delivered).
    left: usize,
    buf: Vec<u8>,
    pos: usize,
    chunk: usize,
}

impl std::io::Read for CbcReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let available = std::io::BufRead::fill_buf(self)?;
        let n = available.len().min(out.len());
        out[..n].copy_from_slice(&available[..n]);
        std::io::BufRead::consume(self, n);
        Ok(n)
    }
}

impl std::io::BufRead for CbcReader<'_> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.pos == self.buf.len() && self.left > 0 {
            let take = self.chunk.min((self.data.len() - self.at) / 16 * 16);
            self.buf.clear();
            for c in self.data[self.at..self.at + take].as_chunks::<16>().0 {
                let mut block = aes::Block::from(*c);
                self.cipher.decrypt_block(&mut block);
                block.iter_mut().zip(self.prev).for_each(|(b, p)| *b ^= p);
                self.prev = *c;
                self.buf.extend_from_slice(&block);
            }
            self.buf.truncate(self.left.min(self.buf.len()));
            self.left -= self.buf.len();
            self.at += take;
            self.pos = 0;
            self.chunk = (self.chunk * 4).min(DECRYPT_CHUNK);
        }
        Ok(&self.buf[self.pos..])
    }
    fn consume(&mut self, n: usize) {
        self.pos += n;
    }
}

/// CRC-32 of the first `limit` bytes written; refuses more, which stops the decoder early.
struct CrcSink {
    hasher: crc32fast::Hasher,
    written: u64,
    limit: u64,
}

impl std::io::Write for CrcSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let take = buf.len().min((self.limit - self.written) as usize);
        if take == 0 && !buf.is_empty() {
            return Err(std::io::Error::other("enough data for the CRC"));
        }
        self.hasher.update(&buf[..take]);
        self.written += take as u64;
        Ok(take)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// ------------------------------------------------------------------ ZipCrypto

pub const CRC_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            k += 1;
        }
        t[n] = c;
        n += 1;
    }
    t
};

const ZIPCRYPTO_HEADER_LEN: usize = 12;

#[derive(Clone, Copy)]
struct ZKeys(u32, u32, u32);

impl ZKeys {
    fn new(pw: &[u8]) -> Self {
        let mut k = ZKeys(0x1234_5678, 0x2345_6789, 0x3456_7890);
        for &c in pw {
            k.update(c);
        }
        k
    }
    #[inline(always)]
    fn update(&mut self, c: u8) {
        self.0 = CRC_TABLE[((self.0 ^ c as u32) & 0xff) as usize] ^ (self.0 >> 8);
        self.1 = self.1.wrapping_add(self.0 & 0xff).wrapping_mul(134_775_813).wrapping_add(1);
        self.2 = CRC_TABLE[((self.2 ^ (self.1 >> 24)) & 0xff) as usize] ^ (self.2 >> 8);
    }
    #[inline(always)]
    fn dec(&mut self, c: u8) -> u8 {
        let t = (self.2 | 2) & 0xffff;
        let p = c ^ ((t.wrapping_mul(t ^ 1) >> 8) as u8);
        self.update(p);
        p
    }
    /// Decrypts the 12-byte encryption header; returns its last byte (the check byte).
    fn decrypt_header(&mut self, header: &[u8]) -> u8 {
        header[..ZIPCRYPTO_HEADER_LEN].iter().fold(0, |_, &c| self.dec(c))
    }
}

/// How many decrypted bytes the cheap deflate filter looks at (the GPU kernel uses the same).
pub const DEFLATE_PROBE_LEN: usize = 32;
const DECRYPT_CHUNK: usize = 4096;

/// Every file's check byte must match (each is a 1-in-256 filter), then the
/// test file is verified by its CRC. The file is decrypted chunk by chunk and
/// a wrong password usually fails within the first chunk, so a large test
/// file costs no more than a small one.
fn zipcrypto(files: &[ZcFile], pw: &[u8]) -> bool {
    let keys = ZKeys::new(pw);
    let mut test_keys = keys;
    if test_keys.decrypt_header(&files[0].data) != files[0].check_byte {
        return false;
    }
    let check_byte_of = |f: &ZcFile| {
        let mut k = keys;
        k.decrypt_header(&f.data)
    };
    if files[1..].iter().any(|f| check_byte_of(f) != f.check_byte) {
        return false;
    }
    let test = &files[0];
    let body = &test.data[ZIPCRYPTO_HEADER_LEN..];
    if !test.known_start.is_empty() {
        let mut k = test_keys;
        if !body.iter().zip(&test.known_start).all(|(&c, &want)| k.dec(c) == want) {
            return false;
        }
    }
    match test.method {
        0 => {
            let mut hasher = crc32fast::Hasher::new();
            decrypt_chunks(test_keys, body, |plain| {
                hasher.update(plain);
                true
            });
            hasher.finalize() == test.crc
        }
        8 => {
            let mut probe = [0u8; DEFLATE_PROBE_LEN];
            let probe = &mut probe[..body.len().min(DEFLATE_PROBE_LEN)];
            let mut k = test_keys;
            probe.iter_mut().zip(body).for_each(|(p, &c)| *p = k.dec(c));
            deflate_plausible(probe, test.unp_size) && inflates_to(test_keys, body, test.unp_size, test.crc)
        }
        _ => true, // unknown compression: only the check bytes remain
    }
}

/// Decrypts `body` in chunks, passing each to `sink` until it returns false.
/// Decryption is a serial ~5 ns per byte and a wrong key usually breaks the
/// deflate stream within its first bytes, so the chunks start small and grow.
fn decrypt_chunks(mut keys: ZKeys, body: &[u8], mut sink: impl FnMut(&[u8]) -> bool) {
    let mut buf = [0u8; DECRYPT_CHUNK];
    let (mut at, mut size) = (0, 64);
    while at < body.len() {
        let chunk = &body[at..(at + size).min(body.len())];
        let plain = &mut buf[..chunk.len()];
        plain.iter_mut().zip(chunk).for_each(|(p, &c)| *p = keys.dec(c));
        if !sink(plain) {
            return;
        }
        at += chunk.len();
        size = (size * 4).min(DECRYPT_CHUNK);
    }
}

thread_local! {
    /// The inflater keeps a 32 KB window; reusing it avoids that allocation per candidate.
    static INFLATER: std::cell::RefCell<Decompress> = std::cell::RefCell::new(Decompress::new(false));
}

/// Does the encrypted deflate stream `body` inflate to exactly `unp` bytes with CRC `crc`.
fn inflates_to(keys: ZKeys, body: &[u8], unp: u64, crc: u32) -> bool {
    INFLATER.with_borrow_mut(|z| {
        z.reset(false);
        let mut out = [0u8; 2 * DECRYPT_CHUNK];
        let mut hasher = crc32fast::Hasher::new();
        let mut verdict = false;
        decrypt_chunks(keys, body, |mut input| {
            loop {
                let (in_before, out_before) = (z.total_in(), z.total_out());
                let Ok(status) = z.decompress(input, &mut out, FlushDecompress::None) else { return false };
                let consumed = (z.total_in() - in_before) as usize;
                let written = (z.total_out() - out_before) as usize;
                input = &input[consumed..];
                hasher.update(&out[..written]);
                if z.total_out() > unp {
                    return false;
                }
                if status == Status::StreamEnd {
                    verdict = z.total_out() == unp && hasher.clone().finalize() == crc;
                    return false;
                }
                if consumed == 0 && written == 0 {
                    return input.is_empty(); // no progress: need more input, or a stuck stream
                }
            }
        });
        verdict
    })
}

const LBASE: [u32; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEXT: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Fast filter: does the start of the stream look like valid deflate.
/// Running out of input counts as plausible.
pub fn deflate_plausible(b: &[u8], unp: u64) -> bool {
    if b.len() >= 5 && (b[0] >> 1) & 3 == 0 {
        return stored_block_plausible(b, unp);
    }
    let mut bits = Bits { b, pos: 0 };
    deflate_block_plausible(&mut bits, unp).unwrap_or(true)
}

/// A stored block's LEN and NLEN must be each other's complement.
fn stored_block_plausible(b: &[u8], unp: u64) -> bool {
    let len = u16::from_le_bytes([b[1], b[2]]);
    let nlen = u16::from_le_bytes([b[3], b[4]]);
    let is_final = b[0] & 1 == 1;
    len == !nlen && !(is_final && len as u64 != unp)
}

struct Bits<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    /// `n` bits, least significant first; `None` past the end of the input.
    fn get(&mut self, n: u32) -> Option<u32> {
        if self.pos + n as usize > self.b.len() * 8 {
            return None;
        }
        let mut v = 0;
        for q in 0..n {
            v |= (((self.b[self.pos >> 3] >> (self.pos & 7)) & 1) as u32) << q;
            self.pos += 1;
        }
        Some(v)
    }
    /// `n` bits, most significant first (Huffman codes).
    fn get_msb(&mut self, n: u32) -> Option<u32> {
        (0..n).try_fold(0, |code, _| Some((code << 1) | self.get(1)?))
    }
}

fn deflate_block_plausible(bits: &mut Bits, unp: u64) -> Option<bool> {
    let is_final = bits.get(1)? == 1;
    match bits.get(2)? {
        0 => None,
        1 => Some(fixed_huffman_plausible(bits, is_final, unp)?),
        2 => {
            let hlit = bits.get(5)?;
            let hdist = bits.get(5)?;
            let hclen = bits.get(4)?;
            if hlit > 29 || hdist > 29 {
                return Some(false);
            }
            // The code-length code must be complete: its Kraft sum is exactly 1 (= 128/128).
            let mut kraft = 0u32;
            for _ in 0..hclen + 4 {
                let l = bits.get(3)?;
                if l > 0 {
                    kraft += 128 >> l;
                }
            }
            Some(kraft == 128)
        }
        _ => Some(false),
    }
}

fn fixed_huffman_plausible(bits: &mut Bits, is_final: bool, unp: u64) -> Option<bool> {
    let mut out = 0u64;
    loop {
        let mut code = bits.get_msb(7)?;
        let sym = if code <= 0x17 {
            256 + code
        } else {
            code = (code << 1) | bits.get(1)?;
            if (0x30..=0xBF).contains(&code) {
                code - 0x30
            } else if (0xC0..=0xC7).contains(&code) {
                280 + code - 0xC0
            } else {
                code = (code << 1) | bits.get(1)?;
                144 + code - 0x190
            }
        };
        match sym {
            0..256 => out += 1,
            256 => return Some(!(is_final && out != unp)),
            286.. => return Some(false),
            _ => {
                let li = (sym - 257) as usize;
                let len = LBASE[li] + bits.get(LEXT[li])?;
                let dc = bits.get_msb(5)? as usize;
                if dc >= DBASE.len() {
                    return Some(false);
                }
                let dist = DBASE[dc] + bits.get(DEXT[dc])?;
                if dist as u64 > out {
                    return Some(false);
                }
                out += len as u64;
            }
        }
        if out > unp {
            return Some(false);
        }
    }
}
