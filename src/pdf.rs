// Author: Lechnio (https://github.com/Lechnio)
//! PDF: reading the Standard security handler (the equivalent of pdf2john),
//! checking passwords for every revision (R2-R7), and the 40-bit RC4 key
//! search that opens old documents without the password.
//!
//! What each revision derives from a password:
//! - R2 (PDF 1.1-1.3): RC4 40-bit, key = MD5(password, O, P, ID); U = RC4(key, padding)
//! - R3/R4 (PDF 1.4-1.7): RC4 or AES-128, the same key hashed 50 more times; U from 20 RC4 passes
//! - R5 (Acrobat 9): AES-256, one SHA-256 of password and salt (deprecated: very fast to guess)
//! - R6 (PDF 2.0): AES-256, Algorithm 2.B (SHA-256/384/512 and AES-128, 64+ data-dependent rounds)
//! - R7 (ISO/TS 32003, V 6): the R6 password check and keys, but strings and
//!   streams in AES-256-GCM (crypt filter /AESV4) instead of AES-256-CBC

use crate::archive::{Kind, Target, hex};
use aes::cipher::{BlockEncrypt, KeyInit};
use sha2::{Digest, Sha256, Sha384, Sha512};
use std::path::Path;

#[path = "pdf_unlock.rs"]
mod unlock;
pub use unlock::{unlocked_path, write_unlocked};

type R<T> = Result<T, String>;

pub const SIGNATURE: &[u8] = b"%PDF-";
/// The text a `$pdf$` hash (pdf2john, hashcat) starts with.
pub const HASH_PREFIX: &[u8] = b"$pdf$";

/// Algorithm 2 padding: appended to passwords shorter than 32 bytes.
const PAD: [u8; 32] = [
    0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08, 0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80,
    0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A,
];

/// R5/R6 hash at most 127 bytes of the password.
const MAX_PW_AES256: usize = 127;

/// Which password a search looks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    /// The password that opens the document (hashcat and John look for this one).
    User,
    /// Chosen when the user password is empty: the document opens anyway, and
    /// only the owner password (the "permissions" password) is unknown.
    Owner,
}

/// What a GPU kernel needs for this document (see the PDF kernels in kernels.cl).
pub enum GpuJob {
    /// `pdf_rc4`: mode 0 = user password, 1 = owner password (empty user
    /// password), 2 = the candidate is the file key. probe 1/2 = check a
    /// stream (RC4/AES) first, see `Probe`.
    Rc4 { mode: u32, rev: u32, key_len: u32, rounds: u32, want: u32, msg: Vec<u32>, msg_blocks: u32, probe: u32, pmsg: Vec<u32>, pdata: Vec<u32> },
    /// `pdf_r5`: word 3 of SHA-256(password, salt) is `want`; the salt as two big-endian words.
    R5User { s0: u32, s1: u32, want: u32 },
    /// `pdf_r5_owner`: word 3 of SHA-256(password, extra) is `want`; `tail` =
    /// extra and the 0x80 that ends the message, as big-endian words.
    R5Owner { tail: Vec<u32>, extra_len: u32, want: u32 },
    /// `pdf_r6`: Algorithm 2.B with this salt and udata (48 bytes, `ulen` of them used).
    R6 { salt: Vec<u8>, udata: Vec<u8>, ulen: u32, want: u32 },
}

/// The longest R5/R6 password the GPU kernels take (PDF_MAX_PW in kernels.cl).
pub const GPU_MAX_PW_AES256: usize = 32;

/// An encrypted FlateDecode stream of the document (R3/R4, 128-bit key). Its
/// plaintext starts with a zlib header, so a password can be tested on it with
/// one MD5 and one RC4 key schedule (or one AES block) instead of the 20 RC4
/// schedules of the /U check; the GPU does that first and /U only for the 1
/// in 2000 that pass. hashcat and John only have the hash and cannot do this.
#[derive(Clone)]
pub struct Probe {
    pub num: u32,
    pub generation: u32,
    /// RC4: the first 2 bytes; AES: the IV and the first block (32 bytes).
    pub data: Vec<u8>,
    pub aes: bool,
}

#[derive(Clone)]
pub struct Pdf {
    pub v: u32,
    pub r: u32,
    /// /Length as written (bits), kept for the hash.
    pub length: i64,
    pub p: i32,
    pub encrypt_metadata: bool,
    pub id: Vec<u8>,
    pub o: Vec<u8>,
    pub u: Vec<u8>,
    pub oe: Vec<u8>,
    pub ue: Vec<u8>,
    /// The crypt filter method of streams (V4-V6): V2 = RC4, AESV2, AESV3, AESV4 (GCM).
    pub cfm: Option<Vec<u8>>,
    /// Length of the file key in bytes: 5-16 for RC4/AES-128, 32 for AES-256.
    pub key_len: usize,
    pub role: Role,
    pub probe: Option<Probe>,
    /// R2-R4: what follows the padded password in the first MD5 (O, P, ID, ...).
    key_tail: Vec<u8>,
    /// R3/R4: MD5(padding, ID), the start of the U computation.
    pad_id_md5: [u8; 16],
}

impl Pdf {
    #[allow(clippy::too_many_arguments)]
    fn new(v: u32, r: u32, length: i64, p: i32, encrypt_metadata: bool, id: Vec<u8>, o: Vec<u8>, u: Vec<u8>, oe: Vec<u8>, ue: Vec<u8>, cfm: Option<Vec<u8>>) -> R<Pdf> {
        if r < 2 {
            return Err(format!("PDF: unknown revision of the Standard security handler (R = {r})"));
        }
        let need = if r <= 4 { 32 } else { 48 };
        if o.len() < need || u.len() < need {
            return Err(format!("PDF: /O and /U must be at least {need} bytes for R{r} (found {} and {})", o.len(), u.len()));
        }
        let key_len = match (v, r) {
            (_, 5..) => 32,
            (4, _) => 16,
            (2 | 3, _) => (length / 8).clamp(5, 16) as usize,
            _ => 5,
        };
        let mut key_tail = o[..32].to_vec();
        key_tail.extend_from_slice(&p.to_le_bytes());
        key_tail.extend_from_slice(&id);
        if r >= 4 && !encrypt_metadata {
            key_tail.extend_from_slice(&[0xff; 4]);
        }
        let pad_id_md5 = {
            let mut m = Md5::new();
            m.update(&PAD);
            m.update(&id);
            m.finish()
        };
        let mut pdf = Pdf { v, r, length, p, encrypt_metadata, id, o, u, oe, ue, cfm, key_len, role: Role::User, probe: None, key_tail, pad_id_md5 };
        if pdf.check(b"") {
            pdf.role = Role::Owner;
        }
        Ok(pdf)
    }

    /// Does this password do what the search is after (see `Role`)?
    pub fn check(&self, pw: &[u8]) -> bool {
        match (self.r, self.role) {
            (..=4, Role::User) => self.rc4_user_padded(&padded(pw)),
            // the user password is empty: O must decrypt to the bare padding
            (..=4, Role::Owner) => self.rc4_owner_recover(pw) == PAD,
            (5, Role::User) => sha256_r5(pw, &self.u[32..40], &[]) == self.u[..32],
            (5, Role::Owner) => sha256_r5(pw, &self.o[32..40], &self.u[..48]) == self.o[..32],
            (_, Role::User) => hash_2b(pw, &self.u[32..40], &[]) == self.u[..32],
            (_, Role::Owner) => hash_2b(pw, &self.o[32..40], &self.u[..48]) == self.o[..32],
        }
    }

    /// Passwords one CPU thread checks at once (roughly 0.1 s).
    pub fn cpu_batch(&self) -> u64 {
        match self.r {
            ..=4 => 4096,
            5 => 1 << 16,
            _ => 128,
        }
    }

    /// Algorithm 2: the file key from the padded user password.
    fn file_key(&self, padded_pw: &[u8; 32]) -> [u8; 16] {
        let mut m = Md5::new();
        m.update(padded_pw);
        m.update(&self.key_tail);
        let mut h = m.finish();
        if self.r >= 3 {
            for _ in 0..50 {
                h = md5(&h[..self.key_len]);
            }
        }
        h
    }

    fn rc4_user_padded(&self, padded_pw: &[u8; 32]) -> bool {
        self.key_opens(&self.file_key(padded_pw)[..self.key_len])
    }

    /// Algorithms 4 and 5: does this file key reproduce /U?
    pub fn key_opens(&self, key: &[u8]) -> bool {
        if self.r == 2 {
            let mut x = PAD;
            rc4(key, &mut x);
            return x[..] == self.u[..32];
        }
        let kx = expand_key(key);
        let mut x = self.pad_id_md5;
        for i in 0..20 {
            rc4_xored(&kx, i, &mut x);
        }
        x[..] == self.u[..16]
    }

    /// Algorithm 7: decrypts /O with the key of an owner password, which
    /// gives the padded user password when the owner password is right.
    fn rc4_owner_recover(&self, pw: &[u8]) -> [u8; 32] {
        let mut h = md5(&padded(pw));
        if self.r >= 3 {
            for _ in 0..50 {
                h = md5(&h);
            }
        }
        let key = &h[..self.key_len];
        let mut x: [u8; 32] = self.o[..32].try_into().unwrap();
        if self.r == 2 {
            rc4(key, &mut x);
        } else {
            let kx = expand_key(key);
            for i in (0..20).rev() {
                rc4_xored(&kx, i, &mut x);
            }
        }
        x
    }

    /// The file key (what every object is encrypted with) from the user
    /// password, `None` if the password is wrong. R5/R6 keep it encrypted in /UE.
    pub fn file_key_from_user(&self, pw: &[u8]) -> Option<Vec<u8>> {
        if self.r <= 4 {
            let key = self.file_key(&padded(pw))[..self.key_len].to_vec();
            return self.key_opens(&key).then_some(key);
        }
        let hash = |salt: &[u8]| if self.r == 5 { sha256_r5(pw, salt, &[]) } else { hash_2b(pw, salt, &[]) };
        if hash(&self.u[32..40]) != self.u[..32] {
            return None;
        }
        aes256_unwrap(&hash(&self.u[40..48]), &self.ue)
    }

    /// A 40-bit RC4 key: all 2^40 keys can be tried, whatever the password.
    pub fn key40_applies(&self) -> bool {
        self.role == Role::User && self.key_len == 5 && self.r <= 4
    }

    /// Does this candidate, taken as the file key, open the document? The R2
    /// key search filters on 4 keystream bytes before the full check.
    pub fn key_check(&self, key: &[u8]) -> bool {
        if key.len() != self.key_len {
            return false;
        }
        if self.r == 2 && key.len() == 5 {
            let want = u32::from_le_bytes(std::array::from_fn(|i| self.u[i] ^ PAD[i]));
            if rc4_40_prefix(key.try_into().unwrap()) != want {
                return false;
            }
        }
        self.key_opens(key)
    }

    /// The 40-bit key search as a mask: every 5-byte key, each byte any of 256 values.
    pub fn key40_mask() -> crate::candidates::Mask {
        crate::candidates::Mask { charset: (0..=255).collect(), min: 5, max: 5 }
    }

    /// The arguments of this document's GPU kernel; `key` = search the file key
    /// (`Kind::PdfKey`) instead of a password.
    pub fn gpu_job(&self, key: bool) -> GpuJob {
        let le = |a: &[u8], b: &[u8]| u32::from_le_bytes(std::array::from_fn(|i| a[i] ^ b[i]));
        let be = |a: &[u8]| u32::from_be_bytes(a[..4].try_into().unwrap());
        match self.r {
            ..=4 => {
                let rounds = if self.r == 2 { 1 } else { 20 };
                let user_want = if self.r == 2 { le(&self.u, &PAD) } else { le(&self.u, &self.pad_id_md5) };
                let (mode, want) = match (key, self.role) {
                    (true, _) => (2, user_want),
                    (false, Role::User) => (0, user_want),
                    (false, Role::Owner) => (1, le(&self.o, &PAD)),
                };
                // the first MD5's message after the padded password, MD5-padded
                let total = 32 + self.key_tail.len();
                let padded_len = (total + 72) / 64 * 64;
                let mut bytes = self.key_tail.clone();
                bytes.push(0x80);
                bytes.resize(padded_len - 32 - 8, 0);
                bytes.extend_from_slice(&((total as u64) * 8).to_le_bytes());
                let msg = if mode == 0 { bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect() } else { vec![0] };
                let (probe, pmsg, pdata) = match &self.probe {
                    Some(pr) if mode == 0 && self.key_len == 16 => {
                        // the object key's MD5 message after the 16-byte file key
                        let mut m = pr.num.to_le_bytes()[..3].to_vec();
                        m.extend_from_slice(&(pr.generation as u16).to_le_bytes());
                        if pr.aes {
                            m.extend_from_slice(b"sAlT");
                        }
                        let total = 16 + m.len();
                        m.push(0x80);
                        m.resize(56 - 16, 0);
                        m.extend_from_slice(&((total as u64) * 8).to_le_bytes());
                        let pmsg = m.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
                        let pdata = if pr.aes {
                            [&pr.data[..4], &pr.data[16..32]].concat().as_chunks::<4>().0.iter().map(|w| u32::from_be_bytes(*w)).collect()
                        } else {
                            vec![u32::from_le_bytes([pr.data[0], pr.data[1], 0, 0])]
                        };
                        (if pr.aes { 2 } else { 1 }, pmsg, pdata)
                    }
                    _ => (0, vec![0], vec![0]),
                };
                GpuJob::Rc4 { mode, rev: self.r, key_len: self.key_len as u32, rounds, want, msg, msg_blocks: (padded_len / 64) as u32, probe, pmsg, pdata }
            }
            5 => match self.role {
                Role::User => GpuJob::R5User { s0: be(&self.u[32..36]), s1: be(&self.u[36..40]), want: sha256_a56(self.u[..32].try_into().unwrap()) },
                Role::Owner => {
                    let extra = [&self.o[32..40], &self.u[..48]].concat();
                    let mut bytes = extra.clone();
                    bytes.push(0x80);
                    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
                    let tail = bytes.as_chunks::<4>().0.iter().map(|w| u32::from_be_bytes(*w)).collect();
                    GpuJob::R5Owner { tail, extra_len: extra.len() as u32, want: be(&self.o[12..16]) }
                }
            },
            _ => match self.role {
                Role::User => GpuJob::R6 { salt: self.u[32..40].to_vec(), udata: vec![0; 48], ulen: 0, want: be(&self.u) },
                Role::Owner => GpuJob::R6 { salt: self.o[32..40].to_vec(), udata: self.u[..48].to_vec(), ulen: 48, want: be(&self.o) },
            },
        }
    }

    /// pdf2john / hashcat format: $pdf$V*R*Length*P*EncryptMetadata*len*ID*len*U*len*O[*len*OE*len*UE].
    pub fn hash(&self) -> String {
        let cap = if self.r <= 4 { 32 } else { 48 };
        let field = |b: &[u8]| {
            let b = &b[..b.len().min(cap)];
            format!("{}*{}", b.len(), hex(b))
        };
        let mut h = format!(
            "$pdf${}*{}*{}*{}*{}*{}*{}*{}",
            self.v,
            self.r,
            self.length,
            self.p,
            self.encrypt_metadata as u8,
            field(&self.id),
            field(&self.u),
            field(&self.o)
        );
        for extra in [&self.oe, &self.ue] {
            if !extra.is_empty() {
                h += &format!("*{}", field(extra));
            }
        }
        h
    }

    pub fn hashcat_mode(&self) -> Option<u32> {
        match self.r {
            2 => Some(10400),
            3 | 4 => Some(10500),
            5 => Some(10600),
            6 => Some(10700),
            _ => None,
        }
    }

    fn method(&self) -> String {
        let bits = self.key_len * 8;
        match self.r {
            2 => "RC4 40-bit, Standard security handler R2 (PDF 1.1-1.3, Acrobat 2-4)".into(),
            3 => format!("RC4 {bits}-bit, Standard security handler R3 (PDF 1.4, Acrobat 5)"),
            4 => {
                let cipher = match self.cfm.as_deref() {
                    Some(b"AESV2") => "AES-128 (CBC)",
                    Some(b"V2") => "RC4 128-bit",
                    Some(b"None") => "no cipher (Identity crypt filter)",
                    _ => "RC4 or AES-128",
                };
                format!("{cipher}, Standard security handler R4 (PDF 1.5-1.7, Acrobat 6-8)")
            }
            5 => "AES-256 (CBC), Standard security handler R5 (Acrobat 9) - deprecated: one SHA-256 per password".into(),
            6 => "AES-256 (CBC), Standard security handler R6 (PDF 2.0), key: SHA-256/384/512 + AES-128, 64+ rounds".into(),
            7 => {
                // V 6 declares at least one AESV4 filter; streams may still use another
                let cipher = match self.cfm.as_deref() {
                    Some(b"AESV3") => "AES-256 (CBC) streams",
                    Some(b"None") => "AES-256-GCM strings, unencrypted streams",
                    _ => "AES-256-GCM",
                };
                format!("{cipher}, Standard security handler R7 (ISO/TS 32003), key: SHA-256/384/512 + AES-128, 64+ rounds (as R6)")
            }
            r => format!("Standard security handler R{r} (newer than R7, checked with the R6 password hash)"),
        }
    }

    /// Which of the permissions the owner password guards are taken away.
    fn blocked(&self) -> Vec<&'static str> {
        let mut bits = vec![(0x4, "printing"), (0x8, "editing"), (0x10, "copying"), (0x20, "annotations")];
        if self.r >= 3 {
            bits.extend([(0x100, "form filling"), (0x400, "page assembly"), (0x800, "high-quality printing")]);
        }
        bits.into_iter().filter(|&(bit, _)| self.p & bit == 0).map(|(_, name)| name).collect()
    }
}

/// The value of `a` after round 56 of the (one-block) SHA-256 that gave
/// `digest`. The last 4 rounds can be undone without their message words:
/// a round's T2 depends only on the a values (b, c, d are earlier a's), so
/// T1 = a - T2, and d before the round = e after it - T1; each d is the a of
/// three rounds before. The R5 kernel compares after round 56, 4 rounds early.
fn sha256_a56(digest: &[u8; 32]) -> u32 {
    const IV: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let s: [u32; 8] = std::array::from_fn(|i| u32::from_be_bytes(digest[4 * i..4 * i + 4].try_into().unwrap()).wrapping_sub(IV[i]));
    let sig0 = |x: u32| x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22);
    let maj = |x: u32, y: u32, z: u32| (x & y) ^ (x & z) ^ (y & z);
    // a_r, a_{r-1}, a_{r-2}, a_{r-3}, e_r -> a_{r-4}
    let undo = |a: u32, a1: u32, a2: u32, a3: u32, e: u32| e.wrapping_sub(a.wrapping_sub(sig0(a1).wrapping_add(maj(a1, a2, a3))));
    let (a63, a62, a61, a60) = (s[0], s[1], s[2], s[3]);
    let a59 = undo(a63, a62, a61, a60, s[4]);
    let a58 = undo(a62, a61, a60, a59, s[5]);
    let a57 = undo(a61, a60, a59, a58, s[6]);
    undo(a60, a59, a58, a57, s[7])
}

/// A file key found by the key search, from its hex form.
pub fn unhex_key(found: &str) -> Option<Vec<u8>> {
    unhex(found)
}

/// /UE or /OE: the 32-byte file key, AES-256-CBC-encrypted with a zero IV and no padding.
fn aes256_unwrap(key: &[u8; 32], wrapped: &[u8]) -> Option<Vec<u8>> {
    use aes::cipher::BlockDecrypt;
    let wrapped = wrapped.get(..32)?;
    let aes = aes::Aes256::new(key.into());
    let mut prev = [0u8; 16];
    let mut out = Vec::with_capacity(32);
    for c in wrapped.as_chunks::<16>().0 {
        let mut block = aes::Block::from(*c);
        aes.decrypt_block(&mut block);
        out.extend(block.iter().zip(&prev).map(|(b, p)| b ^ p));
        prev = *c;
    }
    Some(out)
}

/// A password padded (or cut) to the 32 bytes R2-R4 hash.
fn padded(pw: &[u8]) -> [u8; 32] {
    let n = pw.len().min(32);
    let mut out = PAD;
    out.copy_within(0..32 - n, n);
    out[..n].copy_from_slice(&pw[..n]);
    out
}

/// R5: SHA-256(password, salt, U).
fn sha256_r5(pw: &[u8], salt: &[u8], udata: &[u8]) -> [u8; 32] {
    let pw = &pw[..pw.len().min(MAX_PW_AES256)];
    Sha256::new().chain_update(pw).chain_update(salt).chain_update(udata).finalize().into()
}

/// R6: Algorithm 2.B of ISO 32000-2.
fn hash_2b(pw: &[u8], salt: &[u8], udata: &[u8]) -> [u8; 32] {
    let pw = &pw[..pw.len().min(MAX_PW_AES256)];
    let mut k: Vec<u8> = Sha256::new().chain_update(pw).chain_update(salt).chain_update(udata).finalize().to_vec();
    let mut e: Vec<u8> = Vec::with_capacity(64 * (pw.len() + 64 + udata.len()));
    let mut round = 0u32;
    loop {
        e.clear();
        for _ in 0..64 {
            e.extend_from_slice(pw);
            e.extend_from_slice(&k);
            e.extend_from_slice(udata);
        }
        let key: [u8; 16] = k[..16].try_into().unwrap();
        let aes = aes::Aes128::new(&key.into());
        let mut iv: [u8; 16] = k[16..32].try_into().unwrap();
        for block in e.as_chunks_mut::<16>().0 {
            block.iter_mut().zip(&iv).for_each(|(b, v)| *b ^= v);
            aes.encrypt_block(aes::Block::from_mut_slice(block));
            iv = *block;
        }
        // the first 16 bytes as a big-endian number, mod 3 (256 = 1 mod 3)
        k = match e[..16].iter().map(|&b| b as u32).sum::<u32>() % 3 {
            0 => Sha256::digest(&e).to_vec(),
            1 => Sha384::digest(&e).to_vec(),
            _ => Sha512::digest(&e).to_vec(),
        };
        round += 1;
        if round >= 64 && *e.last().unwrap() as u32 <= round - 32 {
            break;
        }
    }
    k[..32].try_into().unwrap()
}

// ------------------------------------------------------------------ RC4, MD5

const IDENTITY: [u8; 256] = {
    let mut s = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        s[i] = i as u8;
        i += 1;
    }
    s
};

/// The key repeated over the 256 steps of the RC4 key schedule.
fn expand_key(key: &[u8]) -> [u8; 256] {
    std::array::from_fn(|i| key[i % key.len()])
}

/// RC4 with every key byte XORed with `xor` (the R3+ 20-pass loops).
fn rc4_xored(kx: &[u8; 256], xor: u8, data: &mut [u8]) {
    let mut s = IDENTITY;
    let mut j = 0u8;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(kx[i] ^ xor);
        s.swap(i, j as usize);
    }
    rc4_stream(&mut s, data);
}

fn rc4(key: &[u8], data: &mut [u8]) {
    rc4_xored(&expand_key(key), 0, data);
}

fn rc4_stream(s: &mut [u8; 256], data: &mut [u8]) {
    let (mut i, mut j) = (0u8, 0u8);
    for b in data {
        i = i.wrapping_add(1);
        let si = s[i as usize];
        j = j.wrapping_add(si);
        s[i as usize] = s[j as usize];
        s[j as usize] = si;
        *b ^= s[si.wrapping_add(s[i as usize]) as usize];
    }
}

/// The first 4 keystream bytes of a 5-byte RC4 key (the hot loop of the key search).
#[inline]
fn rc4_40_prefix(key: &[u8; 5]) -> u32 {
    let mut s = IDENTITY;
    let mut j = 0u8;
    let mut i = 0;
    while i < 255 {
        for (t, &k) in key.iter().enumerate() {
            j = j.wrapping_add(s[i + t]).wrapping_add(k);
            s.swap(i + t, j as usize);
        }
        i += 5;
    }
    j = j.wrapping_add(s[255]).wrapping_add(key[0]);
    s.swap(255, j as usize);
    let mut out = [0u8; 4];
    rc4_stream(&mut s, &mut out);
    u32::from_le_bytes(out)
}

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11,
    16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

/// floor(|sin(i + 1)| * 2^32), checked by a test.
const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

fn md5_compress(st: &mut [u32; 4], block: &[u8; 64]) {
    let m: [u32; 16] = std::array::from_fn(|i| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap()));
    let [mut a, mut b, mut c, mut d] = *st;
    for i in 0..64 {
        let (f, g) = match i / 16 {
            0 => ((b & c) | (!b & d), i),
            1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let rotated = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]).rotate_left(MD5_S[i]);
        (a, d, c, b) = (d, c, b, b.wrapping_add(rotated));
    }
    for (s, x) in st.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(x);
    }
}

struct Md5 {
    st: [u32; 4],
    buf: [u8; 64],
    fill: usize,
    len: u64,
}

impl Md5 {
    fn new() -> Self {
        Md5 { st: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476], buf: [0; 64], fill: 0, len: 0 }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        while !data.is_empty() {
            let n = (64 - self.fill).min(data.len());
            self.buf[self.fill..self.fill + n].copy_from_slice(&data[..n]);
            self.fill += n;
            data = &data[n..];
            if self.fill == 64 {
                md5_compress(&mut self.st, &self.buf);
                self.fill = 0;
            }
        }
    }

    fn finish(mut self) -> [u8; 16] {
        let bits = self.len.wrapping_mul(8);
        self.buf[self.fill] = 0x80;
        self.buf[self.fill + 1..].fill(0);
        if self.fill >= 56 {
            md5_compress(&mut self.st, &self.buf);
            self.buf = [0; 64];
        }
        self.buf[56..].copy_from_slice(&bits.to_le_bytes());
        md5_compress(&mut self.st, &self.buf);
        let mut out = [0u8; 16];
        for (o, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.st) {
            *o = w.to_le_bytes();
        }
        out
    }
}

fn md5(data: &[u8]) -> [u8; 16] {
    let mut m = Md5::new();
    m.update(data);
    m.finish()
}

// ------------------------------------------------------------------ analysis

/// `shortcuts`: may a stream of the document be assumed standard zlib (see
/// `Probe`)? --no-shortcuts turns that off.
pub fn analyze(path: &Path, shortcuts: bool) -> R<Target> {
    let data = std::fs::read(path).map_err(|e| format!("cannot open file: {e}"))?;
    analyze_with(&data, shortcuts)
}

#[cfg(test)]
pub fn analyze_bytes(d: &[u8]) -> R<Target> {
    analyze_with(d, true)
}

fn analyze_with(d: &[u8], shortcuts: bool) -> R<Target> {
    let version = find(d, SIGNATURE).map(|p| {
        let v = &d[p + 5..d.len().min(p + 8)];
        String::from_utf8_lossy(v).trim().to_string()
    });
    let Some(trailer) = find_trailer(d) else {
        if find(d, b"/Encrypt").is_some() {
            return Err("PDF: the file is encrypted, but its trailer could not be read (damaged file?)".into());
        }
        let mut t = Target::plain("PDF");
        t.note = Some("the document is not encrypted".into());
        return Ok(t);
    };
    let enc = match resolve(d, get(&trailer, b"Encrypt")) {
        Some(Obj::Dict(e)) => e,
        _ => return Err("PDF: the encryption dictionary could not be found (it may sit in a compressed object stream)".into()),
    };
    let filter = name_of(get(&enc, b"Filter")).unwrap_or_default();
    if filter != b"Standard" {
        let filter = String::from_utf8_lossy(&filter).into_owned();
        let mut t = Target::new("PDF", format!("security handler /{filter}"));
        t.note = Some(if filter.contains("PubSec") || filter.contains("PPKLite") {
            "public-key (certificate) encryption: the file key is wrapped for the recipients' certificates, so there is no password to recover".into()
        } else {
            format!("the /{filter} security handler is not supported (only /Standard, the password one)")
        });
        return Ok(t);
    }
    let int = |key: &[u8]| match resolve(d, get(&enc, key)) {
        Some(Obj::Int(n)) => Some(n),
        _ => None,
    };
    let bytes = |key: &[u8]| match resolve(d, get(&enc, key)) {
        Some(Obj::Str(s)) => s,
        _ => vec![],
    };
    let v = int(b"V").unwrap_or(0) as u32;
    let r = int(b"R").ok_or("PDF: the encryption dictionary has no /R")? as u32;
    let p = int(b"P").ok_or("PDF: the encryption dictionary has no /P")? as i32;
    let encrypt_metadata = !matches!(resolve(d, get(&enc, b"EncryptMetadata")), Some(Obj::Bool(false)));
    let cfm = crypt_method(d, &enc);
    let id = match resolve(d, get(&trailer, b"ID")) {
        Some(Obj::Arr(a)) => match a.first() {
            Some(Obj::Str(s)) => s.clone(),
            _ => vec![],
        },
        _ => vec![],
    };
    let mut pdf = Pdf::new(v, r, int(b"Length").unwrap_or(40), p, encrypt_metadata, id, bytes(b"O"), bytes(b"U"), bytes(b"OE"), bytes(b"UE"), cfm)?;
    if shortcuts && (3..=4).contains(&pdf.r) && pdf.key_len == 16 && pdf.role == Role::User {
        let encrypt_obj = match get(&trailer, b"Encrypt") {
            Some(Obj::Ref(n, g)) => Some((*n, *g)),
            _ => None,
        };
        pdf.probe = find_probe(d, &pdf, encrypt_obj);
    }
    let mut t = target_for(pdf);
    if let Some(v) = version {
        t.details.insert(0, format!("Version     : PDF {v}"));
    }
    Ok(t)
}

/// A `$pdf$` hash (pdf2john, hashcat), e.g. a `.hash` file this program wrote.
pub fn from_hash(text: &str) -> R<Target> {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
    // john writes "file.pdf:$pdf$..."
    let line = line.find("$pdf$").map(|p| &line[p..]).unwrap_or(line);
    let body = line.strip_prefix("$pdf$").ok_or("not a $pdf$ hash")?;
    let f: Vec<&str> = body.split('*').collect();
    if f.len() != 11 && f.len() != 15 {
        return Err(format!("$pdf$ hash: expected 11 or 15 fields separated by '*', found {}", f.len()));
    }
    let num = |i: usize| f[i].parse::<i64>().map_err(|_| format!("$pdf$ hash: field {} is not a number", i + 1));
    let bytes = |i: usize| unhex(f[i]).ok_or_else(|| format!("$pdf$ hash: field {} is not hex", i + 1));
    let (oe, ue) = if f.len() == 15 { (bytes(12)?, bytes(14)?) } else { (vec![], vec![]) };
    let pdf = Pdf::new(num(0)? as u32, num(1)? as u32, num(2)?, num(3)? as i32, num(4)? != 0, bytes(6)?, bytes(10)?, bytes(8)?, oe, ue, None)?;
    let mut t = target_for(pdf);
    t.details.insert(0, "Source      : a $pdf$ hash (pdf2john / hashcat format), not the document".into());
    Ok(t)
}

fn target_for(pdf: Pdf) -> Target {
    let mut t = Target::new("PDF", pdf.method());
    t.details.push(format!("Handler     : V {}, R {}, file key {} bits", pdf.v, pdf.r, pdf.key_len * 8));
    let blocked = pdf.blocked();
    t.details.push(format!(
        "Permissions : P = {} - {}",
        pdf.p,
        if blocked.is_empty() { "everything allowed".to_string() } else { format!("blocked: {}", blocked.join(", ")) }
    ));
    if !pdf.encrypt_metadata {
        t.details.push("Metadata    : not encrypted (the XMP metadata is readable without the password)".into());
    }
    t.details.push(format!("Document ID : {}", if pdf.id.is_empty() { "(none)".into() } else { hex(&pdf.id) }));
    if pdf.role == Role::Owner {
        t.details.push("Password    : the document opens WITHOUT a password - only the owner (permissions) password is set".into());
        t.note = Some(
            "the restrictions the owner password guards need no password to remove: an unlocked copy \
             is written at once. The owner password itself is searched for only with --owner-password \
             (hashcat and John would look for the empty user password)."
                .into(),
        );
    } else if pdf.key40_applies() {
        t.details.push("Key         : 40 bits - the file key can be found by trying all 2^40 keys, whatever the password".into());
    }
    if pdf.r == 5 {
        t.details.push("Weakness    : R5 checks a password with a single SHA-256, so guessing runs very fast".into());
    }
    if pdf.r == 7 {
        t.details.push("Hash        : R7 checks passwords exactly as R6 does; with *7* changed to *6* the hash is an R6 one (hashcat -m 10700)".into());
    }
    if let Some(pr) = &pdf.probe {
        t.details.push(format!(
            "Shortcut    : object {} {} (a FlateDecode stream) must decrypt to a zlib header - checked before /U, about 20x less work per password",
            pr.num, pr.generation
        ));
        t.known_assumption = Some(format!("object {} {} of the PDF is a standard zlib (FlateDecode) stream", pr.num, pr.generation));
    }
    t.hash = Some(pdf.hash());
    t.hashcat_mode = pdf.hashcat_mode();
    t.kind = Some(Kind::Pdf(Box::new(pdf)));
    t
}

/// The first encrypted FlateDecode stream with enough data (see `Probe`):
/// not the cross-reference stream (never encrypted), not unencrypted metadata,
/// and only streams whose first filter is FlateDecode.
fn find_probe(d: &[u8], pdf: &Pdf, encrypt_obj: Option<(u32, u32)>) -> Option<Probe> {
    let aes = match (pdf.v, pdf.cfm.as_deref()) {
        (4, Some(b"AESV2")) => true,
        (4, Some(b"V2")) | (2 | 3, _) => false,
        _ => return None,
    };
    let need = if aes { 32 } else { 2 };
    for p in positions(d, b"obj") {
        if !d.get(p + 3).is_none_or(|&c| is_ws(c) || is_delim(c)) {
            continue;
        }
        let Some((num, generation)) = obj_number_before(d, p) else { continue };
        if Some((num, generation)) == encrypt_obj {
            continue;
        }
        let mut ps = Parser { b: d, i: p + 3 };
        let Ok(Obj::Dict(dict)) = ps.value(0) else { continue };
        ps.ws();
        if !d[ps.i..].starts_with(b"stream") {
            continue;
        }
        // the data starts after "stream" and CRLF or LF
        let mut at = ps.i + 6;
        if d.get(at) == Some(&b'\r') {
            at += 1;
        }
        if d.get(at) != Some(&b'\n') {
            continue;
        }
        at += 1;
        let ty = name_of(get(&dict, b"Type"));
        if ty.as_deref() == Some(b"XRef") || (ty.as_deref() == Some(b"Metadata") && !pdf.encrypt_metadata) {
            continue;
        }
        let filters: Vec<Vec<u8>> = match get(&dict, b"Filter") {
            Some(Obj::Name(n)) => vec![n.clone()],
            Some(Obj::Arr(a)) => a.iter().filter_map(|f| name_of(Some(f))).collect(),
            _ => vec![],
        };
        if filters.first().map(Vec::as_slice) != Some(b"FlateDecode") || filters.iter().any(|f| f == b"Crypt") {
            continue;
        }
        let long_enough = matches!(resolve(d, get(&dict, b"Length")), Some(Obj::Int(n)) if n >= need as i64);
        if let (true, Some(data)) = (long_enough, d.get(at..at + need)) {
            return Some(Probe { num, generation, data: data.to_vec(), aes });
        }
    }
    None
}

/// The method of the default stream crypt filter (V4 and V5 only).
fn crypt_method(d: &[u8], enc: &Dict) -> Option<Vec<u8>> {
    filter_method(d, enc, b"StmF")
}

/// The method (CFM) of the crypt filter that `which` (StmF or StrF) names;
/// "None" for the Identity filter, which is also the default when it is missing.
fn filter_method(d: &[u8], enc: &Dict, which: &[u8]) -> Option<Vec<u8>> {
    let name = name_of(get(enc, which))?;
    if name == b"Identity" {
        return Some(b"None".to_vec());
    }
    let Some(Obj::Dict(cf)) = resolve(d, get(enc, b"CF")) else { return None };
    let Some(Obj::Dict(filter)) = resolve(d, get(&cf, &name)) else { return None };
    name_of(get(&filter, b"CFM"))
}

// ------------------------------------------------------------------ a minimal PDF object reader

#[derive(Clone, Debug, PartialEq)]
enum Obj {
    Int(i64),
    /// As written, so that it is written back the same.
    Real(Vec<u8>),
    Bool(bool),
    Null,
    Name(Vec<u8>),
    Str(Vec<u8>),
    Arr(Vec<Obj>),
    Dict(Dict),
    Ref(u32, u32),
}

type Dict = Vec<(Vec<u8>, Obj)>;

fn get<'a>(d: &'a Dict, key: &[u8]) -> Option<&'a Obj> {
    d.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn name_of(o: Option<&Obj>) -> Option<Vec<u8>> {
    match o {
        Some(Obj::Name(n)) => Some(n.clone()),
        _ => None,
    }
}

/// Follows an indirect reference (one level; dictionary values rarely chain).
fn resolve(d: &[u8], o: Option<&Obj>) -> Option<Obj> {
    match o? {
        Obj::Ref(n, g) => {
            let at = find_obj(d, *n, *g)?;
            Parser { b: d, i: at }.value(0).ok()
        }
        other => Some(other.clone()),
    }
}

fn is_ws(c: u8) -> bool {
    matches!(c, 0 | 9 | 10 | 12 | 13 | 32)
}

fn is_delim(c: u8) -> bool {
    matches!(c, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    const MAX_DEPTH: u32 = 32;

    fn ws(&mut self) {
        while let Some(&c) = self.b.get(self.i) {
            if is_ws(c) {
                self.i += 1;
            } else if c == b'%' {
                while self.b.get(self.i).is_some_and(|&c| c != b'\n' && c != b'\r') {
                    self.i += 1;
                }
            } else {
                break;
            }
        }
    }

    fn value(&mut self, depth: u32) -> R<Obj> {
        if depth > Self::MAX_DEPTH {
            return Err("PDF: objects nested too deeply".into());
        }
        self.ws();
        let b = self.b;
        let c = *b.get(self.i).ok_or("PDF: unexpected end of file")?;
        match c {
            b'<' if b.get(self.i + 1) == Some(&b'<') => {
                self.i += 2;
                let mut dict = vec![];
                loop {
                    self.ws();
                    match b.get(self.i) {
                        Some(b'>') if b.get(self.i + 1) == Some(&b'>') => {
                            self.i += 2;
                            return Ok(Obj::Dict(dict));
                        }
                        Some(b'/') => {
                            let key = self.name();
                            let value = self.value(depth + 1)?;
                            dict.push((key, value));
                        }
                        _ => return Err("PDF: malformed dictionary".into()),
                    }
                }
            }
            b'<' => self.hex_string().map(Obj::Str),
            b'(' => self.literal().map(Obj::Str),
            b'[' => {
                self.i += 1;
                let mut arr = vec![];
                loop {
                    self.ws();
                    match b.get(self.i) {
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Obj::Arr(arr));
                        }
                        Some(_) => arr.push(self.value(depth + 1)?),
                        None => return Err("PDF: unterminated array".into()),
                    }
                }
            }
            b'/' => Ok(Obj::Name(self.name())),
            b'0'..=b'9' | b'+' | b'-' | b'.' => self.number(),
            _ => {
                let start = self.i;
                while b.get(self.i).is_some_and(|&c| !is_ws(c) && !is_delim(c)) {
                    self.i += 1;
                }
                match &b[start..self.i] {
                    b"true" => Ok(Obj::Bool(true)),
                    b"false" => Ok(Obj::Bool(false)),
                    b"null" => Ok(Obj::Null),
                    w => Err(format!("PDF: unexpected {:?}", String::from_utf8_lossy(&w[..w.len().min(20)]))),
                }
            }
        }
    }

    fn name(&mut self) -> Vec<u8> {
        let b = self.b;
        self.i += 1;
        let mut out = vec![];
        while let Some(&c) = b.get(self.i).filter(|&&c| !is_ws(c) && !is_delim(c)) {
            let escaped = (c == b'#').then(|| b.get(self.i + 1..self.i + 3).and_then(|h| unhex(std::str::from_utf8(h).ok()?))).flatten();
            match escaped {
                Some(v) => {
                    out.push(v[0]);
                    self.i += 3;
                }
                None => {
                    out.push(c);
                    self.i += 1;
                }
            }
        }
        out
    }

    fn digits(&mut self) -> Option<u64> {
        let start = self.i;
        while self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
            self.i += 1;
        }
        std::str::from_utf8(&self.b[start..self.i]).ok()?.parse().ok()
    }

    fn number(&mut self) -> R<Obj> {
        let start = self.i;
        while self.b.get(self.i).is_some_and(|c| matches!(c, b'0'..=b'9' | b'+' | b'-' | b'.')) {
            self.i += 1;
        }
        let text = &self.b[start..self.i];
        if text.contains(&b'.') {
            return Ok(Obj::Real(text.to_vec()));
        }
        let n: i64 = std::str::from_utf8(text).ok().and_then(|s| s.parse().ok()).ok_or("PDF: malformed number")?;
        // "12 0 R" is a reference
        if (0..=u32::MAX as i64).contains(&n) {
            let after = self.i;
            self.ws();
            if let Some(g) = self.digits().filter(|&g| g <= u32::MAX as u64) {
                self.ws();
                let at_r = self.b.get(self.i) == Some(&b'R');
                if at_r && self.b.get(self.i + 1).is_none_or(|&c| is_ws(c) || is_delim(c)) {
                    self.i += 1;
                    return Ok(Obj::Ref(n as u32, g as u32));
                }
            }
            self.i = after;
        }
        Ok(Obj::Int(n))
    }

    fn hex_string(&mut self) -> R<Vec<u8>> {
        let mut nibbles = vec![];
        self.i += 1;
        while let Some(&c) = self.b.get(self.i) {
            self.i += 1;
            match c {
                b'>' => {
                    if nibbles.len() % 2 == 1 {
                        nibbles.push(0);
                    }
                    return Ok(nibbles.chunks(2).map(|p| p[0] << 4 | p[1]).collect());
                }
                c if c.is_ascii_hexdigit() => nibbles.push((c as char).to_digit(16).unwrap() as u8),
                c if is_ws(c) => {}
                _ => return Err("PDF: malformed hex string".into()),
            }
        }
        Err("PDF: unterminated hex string".into())
    }

    fn literal(&mut self) -> R<Vec<u8>> {
        let b = self.b;
        let mut i = self.i + 1;
        let mut depth = 1;
        let mut out = vec![];
        while let Some(&c) = b.get(i) {
            i += 1;
            match c {
                b'\\' => {
                    let Some(&e) = b.get(i) else { break };
                    i += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'0'..=b'7' => {
                            let mut v = (e - b'0') as u32;
                            for _ in 0..2 {
                                match b.get(i) {
                                    Some(&o @ b'0'..=b'7') => {
                                        v = v * 8 + (o - b'0') as u32;
                                        i += 1;
                                    }
                                    _ => break,
                                }
                            }
                            out.push(v as u8);
                        }
                        // a backslash before the end of a line continues the string
                        b'\r' => {
                            if b.get(i) == Some(&b'\n') {
                                i += 1;
                            }
                        }
                        b'\n' => {}
                        _ => out.push(e),
                    }
                }
                b'(' => {
                    depth += 1;
                    out.push(c);
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.i = i;
                        return Ok(out);
                    }
                    out.push(c);
                }
                _ => out.push(c),
            }
        }
        Err("PDF: unterminated string".into())
    }
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect()
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

fn positions(h: &[u8], n: &[u8]) -> Vec<usize> {
    h.windows(n.len()).enumerate().filter(|(_, w)| *w == n).map(|(i, _)| i).collect()
}

/// "12 0" in front of the `obj` keyword at `p`.
fn obj_number_before(d: &[u8], p: usize) -> Option<(u32, u32)> {
    let mut i = p;
    let back_ws = |i: &mut usize| {
        let end = *i;
        while *i > 0 && is_ws(d[*i - 1]) {
            *i -= 1;
        }
        *i < end
    };
    let back_num = |i: &mut usize| -> Option<u32> {
        let end = *i;
        while *i > 0 && end - *i < 10 && d[*i - 1].is_ascii_digit() {
            *i -= 1;
        }
        std::str::from_utf8(&d[*i..end]).ok()?.parse().ok()
    };
    if !back_ws(&mut i) {
        return None;
    }
    let g = back_num(&mut i)?;
    if !back_ws(&mut i) {
        return None;
    }
    let n = back_num(&mut i)?;
    (i == 0 || is_ws(d[i - 1]) || is_delim(d[i - 1])).then_some((n, g))
}

/// Where the body of object `n g` starts (its last definition: incremental
/// updates append newer versions).
fn find_obj(d: &[u8], n: u32, g: u32) -> Option<usize> {
    positions(d, b"obj")
        .into_iter()
        .filter(|&p| d.get(p + 3).is_none_or(|&c| is_ws(c) || is_delim(c)))
        .rfind(|&p| obj_number_before(d, p) == Some((n, g)))
        .map(|p| p + 3)
}

/// The trailer dictionary that names the encryption dictionary: the one
/// `startxref` points at, else any `trailer` or cross-reference stream, newest first.
fn find_trailer(d: &[u8]) -> Option<Dict> {
    let mut starts = vec![];
    let from_startxref = positions(d, b"startxref").last().and_then(|&p| {
        let mut ps = Parser { b: d, i: p + 9 };
        ps.ws();
        let off = ps.digits()? as usize;
        let mut ps = Parser { b: d, i: off };
        ps.ws();
        let at = ps.i;
        if d.get(at..at + 4)? == b"xref" {
            Some(find(&d[at..], b"trailer")? + at + 7)
        } else {
            Some(find(d.get(at..at + 40)?, b"obj")? + at + 3)
        }
    });
    starts.extend(from_startxref);
    starts.extend(positions(d, b"trailer").into_iter().rev().map(|p| p + 7));
    let xref_streams = positions(d, b"/XRef").into_iter().rev().filter_map(|p| {
        let window = &d[p.saturating_sub(4096)..p];
        let obj = window.windows(3).rposition(|w| w == b"obj")?;
        Some(p.saturating_sub(4096) + obj + 3)
    });
    starts.extend(xref_streams);
    starts.into_iter().find_map(|at| match (Parser { b: d, i: at }).value(0) {
        Ok(Obj::Dict(dict)) if get(&dict, b"Encrypt").is_some() => Some(dict),
        _ => None,
    })
}

/// A document of revision `r` made here for the end-to-end tests: `password`
/// is the user password, or (with `owner`) the owner password of a document
/// whose user password is empty.
#[cfg(test)]
pub fn target(r: u32, owner: bool, password: &[u8]) -> Kind {
    let (user, owner_pw): (&[u8], &[u8]) = if owner { (b"", password) } else { (password, b"owner") };
    let id = vec![7u8; 16];
    let pdf = if r <= 4 {
        let (v, length) = match r {
            2 => (1, 40),
            3 => (2, 128),
            _ => (4, 128),
        };
        // Algorithm 3: O = the padded user password RC4-encrypted with the owner key
        let draft = Pdf::new(v, r, length, -4, true, id.clone(), vec![0; 32], vec![0; 32], vec![], vec![], None).unwrap();
        let mut h = md5(&padded(owner_pw));
        if r >= 3 {
            for _ in 0..50 {
                h = md5(&h);
            }
        }
        let kx = expand_key(&h[..draft.key_len]);
        let mut o = padded(user).to_vec();
        for i in 0..if r == 2 { 1 } else { 20 } {
            rc4_xored(&kx, i, &mut o);
        }
        let with_o = Pdf::new(v, r, length, -4, true, id.clone(), o.clone(), vec![0; 32], vec![], vec![], None).unwrap();
        let u = encrypt_u(&with_o, &with_o.file_key(&padded(user))[..with_o.key_len]);
        Pdf::new(v, r, length, -4, true, id, o, u, vec![], vec![], None).unwrap()
    } else {
        let hash = |pw: &[u8], salt: &[u8], udata: &[u8]| if r == 5 { sha256_r5(pw, salt, udata) } else { hash_2b(pw, salt, udata) };
        let u = [&hash(user, &[1; 8], &[])[..], &[1; 8], &[2; 8]].concat();
        let o = [&hash(owner_pw, &[3; 8], &u)[..], &[3; 8], &[4; 8]].concat();
        // /UE and /OE wrap the file key with the hash of the key salt (bytes 40..48)
        let ue = aes256_wrap(&hash(user, &u[40..48], &[]), &TEST_FILE_KEY);
        let oe = aes256_wrap(&hash(owner_pw, &o[40..48], &u), &TEST_FILE_KEY);
        let (v, cfm) = if r == 7 { (6, b"AESV4".to_vec()) } else { (5, b"AESV3".to_vec()) };
        Pdf::new(v, r, 256, -4, true, id, o, u, oe, ue, Some(cfm)).unwrap()
    };
    Kind::Pdf(Box::new(pdf))
}

/// The file key of the R5-R7 documents `target` makes.
#[cfg(test)]
pub const TEST_FILE_KEY: [u8; 32] = *b"synthetic 32-byte file key, R5+!";

/// What `aes256_unwrap` undoes: AES-256-CBC, zero IV, no padding.
#[cfg(test)]
fn aes256_wrap(key: &[u8; 32], plain: &[u8; 32]) -> Vec<u8> {
    let aes = aes::Aes256::new(key.into());
    let mut prev = [0u8; 16];
    let mut out = vec![];
    for p in plain.as_chunks::<16>().0 {
        let mut block = aes::Block::from(std::array::from_fn::<u8, 16, _>(|i| p[i] ^ prev[i]));
        aes.encrypt_block(&mut block);
        prev = block.into();
        out.extend_from_slice(&prev);
    }
    out
}

/// `target(r, false, password)` with a stream to probe: a zlib start encrypted
/// with the object key, by RC4 or (R4, AESV2) AES-128-CBC.
#[cfg(test)]
pub fn probe_target(r: u32, aes: bool, password: &[u8]) -> Kind {
    let Kind::Pdf(mut pdf) = target(r, false, password) else { unreachable!() };
    let key = pdf.file_key(&padded(password));
    let (num, generation) = (12u32, 0u32);
    let mut m = key.to_vec();
    m.extend_from_slice(&num.to_le_bytes()[..3]);
    m.extend_from_slice(&(generation as u16).to_le_bytes());
    if aes {
        m.extend_from_slice(b"sAlT");
        pdf.cfm = Some(b"AESV2".to_vec());
    }
    let object_key = md5(&m);
    let mut plain = *b"\x78\x9c+H,*JMQ(I-.Q\xc8\xcc\x2b\x51\x28\x2e\x29\x4a\x4d\xcc\x05\x00\x00\x00\x00";
    let data = if aes {
        let iv = [9u8; 16];
        let mut block = aes::Block::from(std::array::from_fn::<u8, 16, _>(|i| plain[i] ^ iv[i]));
        aes::Aes128::new(&object_key.into()).encrypt_block(&mut block);
        [&iv[..], &block[..]].concat()
    } else {
        rc4(&object_key, &mut plain[..2]);
        plain[..2].to_vec()
    };
    pdf.probe = Some(Probe { num, generation, data, aes });
    Kind::Pdf(pdf)
}

/// /U as Algorithm 4 (R2) or 5 (R3+) makes it from a file key.
#[cfg(test)]
fn encrypt_u(pdf: &Pdf, key: &[u8]) -> Vec<u8> {
    if pdf.r == 2 {
        let mut x = PAD.to_vec();
        rc4(key, &mut x);
        return x;
    }
    let kx = expand_key(key);
    let mut x = pdf.pad_id_md5.to_vec();
    for i in 0..20 {
        rc4_xored(&kx, i, &mut x);
    }
    x.resize(32, 0);
    x
}

/// A 40-bit document (R2, or R3 with /Length 40) whose file key is `key`.
#[cfg(test)]
pub fn key_target(r: u32, key: &[u8]) -> Kind {
    let draft = Pdf::new(r - 1, r, 40, -4, true, vec![9; 16], vec![5; 32], vec![0; 32], vec![], vec![], None).unwrap();
    let u = encrypt_u(&draft, key);
    Kind::PdfKey(Box::new(Pdf::new(r - 1, r, 40, -4, true, vec![9; 16], vec![5; 32], u, vec![], vec![], None).unwrap()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// JavaScript's unescape(): "%xx" is a byte, anything else is itself.
    fn unescape(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        let mut out = vec![];
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' {
                out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap());
                i += 3;
            } else {
                out.push(b[i]);
                i += 1;
            }
        }
        out
    }

    // Test vectors from pdf.js (test/unit/crypto_spec.js, Apache-2.0).
    const FILE_ID1: &str = "%F6%C6%AF%17%F3rR%8DRM%9A%80%D1%EF%DF%18";
    const FILE_ID2: &str = "%3CL_%3AD%96%AF@%9A%9D%B3%3Cx%1Cv%AC";
    const DICT1_O: &str = "%80%C3%04%96%91o%20sl%3A%E6%1B%13T%91%F2%0DV%12%E3%FF%5E%BB%E9VO%D8k%9A%CA%7C%5D";
    const DICT1_U: &str = "j%0C%8D%3EY%19%00%BCjd%7D%91%BD%AA%00%18%00%00%00%00%00%00%00%00%00%00%00%00%00%00%00%00";
    const DICT2_O: &str = "sF%14v.y5%27%DB%97%0A5%22%B3%E1%D4%AD%BD%9B%3C%B4%A5%89u%15%B2Y%F1h%D9%E9%F4";
    const DICT2_U: &str = "%93%04%89%A9%BF%8AE%A6%88%A2%DB%C2%A0%A8gn%00%00%00%00%00%00%00%00%00%00%00%00%00%00%00%00";
    const DICT2_U_PLAIN_METADATA: &str = "5%9B%19%97%A5%84%C3D%8C%D9%9B%FAi%0D%F9%09%00%00%00%00%00%00%00%00%00%00%00%00%00%00%00%00";

    fn dict1() -> Pdf {
        Pdf::new(2, 3, 128, -1028, true, unescape(FILE_ID1), unescape(DICT1_O), unescape(DICT1_U), vec![], vec![], None).unwrap()
    }

    fn aes256(r: u32, u: &[u8], o_hash: &[u8], o_validation: &[u8], o_key_salt: &[u8]) -> Pdf {
        let o = [o_hash, o_validation, o_key_salt].concat();
        Pdf::new(5, r, 256, -1084, true, unescape(FILE_ID1), o, u.to_vec(), vec![], vec![], None).unwrap()
    }

    #[test]
    fn md5_constants_and_vectors() {
        for (i, k) in MD5_K.iter().enumerate() {
            assert_eq!(*k, ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32, "MD5_K[{i}]");
        }
        assert_eq!(hex(&md5(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(&md5(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        let long: Vec<u8> = b"1234567890".iter().cycle().take(80).copied().collect();
        assert_eq!(hex(&md5(&long)), "57edf4a22be3c955ac49da2e2107b67a");
    }

    #[test]
    fn rc4_vector() {
        let mut data = *b"Plaintext";
        rc4(b"Key", &mut data);
        assert_eq!(hex(&data), "bbf316e8d940af0ad3");
        let key = [1, 2, 3, 4, 5];
        let mut stream = [0u8; 4];
        rc4(&key, &mut stream);
        assert_eq!(rc4_40_prefix(&key), u32::from_le_bytes(stream));
    }

    #[test]
    fn r3_user_and_owner() {
        let pdf = dict1();
        assert_eq!(pdf.role, Role::User);
        assert!(pdf.check(b"123456"));
        assert!(!pdf.check(b"wrong"));
        assert!(!pdf.check(b""));
        // the owner password decrypts /O to the padded user password
        assert_eq!(pdf.rc4_owner_recover(b"654321"), padded(b"123456"));
        assert!(!pdf.key40_applies());
    }

    #[test]
    fn r4_blank_user_password_and_plain_metadata() {
        let pdf = Pdf::new(4, 4, 128, -1084, true, unescape(FILE_ID2), unescape(DICT2_O), unescape(DICT2_U), vec![], vec![], None).unwrap();
        assert_eq!(pdf.role, Role::Owner, "an empty user password opens it");
        let plain = Pdf::new(4, 4, 128, -1084, false, unescape(FILE_ID2), unescape(DICT2_O), unescape(DICT2_U_PLAIN_METADATA), vec![], vec![], None).unwrap();
        assert_eq!(plain.role, Role::Owner, "EncryptMetadata false changes the key");
    }

    // PDF17Algorithm / PDF20Algorithm vectors (pdf.js), passwords "user" and "owner".
    const R5_U: [u8; 48] = [
        131, 242, 143, 160, 87, 2, 138, 134, 79, 253, 189, 173, 224, 73, 144, 241, 190, 81, 197, 15, 249, 105, 145, 151, 15, 194, 65, 3, 1, 126, 187, 221, 117,
        169, 4, 32, 159, 101, 22, 220, 168, 94, 215, 192, 100, 38, 188, 40,
    ];
    const R5_O: [u8; 32] = [
        60, 98, 137, 35, 51, 101, 200, 152, 210, 178, 226, 228, 134, 205, 163, 24, 204, 126, 177, 36, 106, 50, 36, 125, 210, 172, 171, 120, 222, 108, 139, 115,
    ];
    const R6_U: [u8; 48] = [
        94, 230, 205, 75, 166, 99, 250, 76, 219, 128, 17, 85, 57, 17, 33, 164, 150, 46, 103, 176, 160, 156, 187, 233, 166, 223, 163, 253, 147, 235, 95, 184, 83,
        245, 146, 101, 198, 247, 34, 198, 191, 11, 16, 94, 237, 216, 20, 175,
    ];
    const R6_O: [u8; 32] = [
        88, 232, 62, 54, 245, 26, 245, 209, 137, 123, 221, 72, 199, 49, 37, 217, 31, 74, 115, 167, 127, 158, 176, 77, 45, 163, 87, 47, 39, 90, 217, 141,
    ];

    #[test]
    fn r5_user_and_owner() {
        let mut pdf = aes256(5, &R5_U, &R5_O, &[243, 118, 71, 153, 128, 17, 101, 62], &[200, 245, 242, 12, 218, 123, 24, 120]);
        assert!(pdf.check(b"user") && !pdf.check(b"owner") && !pdf.check(b"wrong"));
        pdf.role = Role::Owner;
        assert!(pdf.check(b"owner") && !pdf.check(b"user"));
    }

    #[test]
    fn r6_user_and_owner() {
        let mut pdf = aes256(6, &R6_U, &R6_O, &[142, 232, 169, 208, 202, 214, 5, 185], &[29, 208, 185, 46, 11, 76, 135, 149]);
        assert!(pdf.check(b"user") && !pdf.check(b"wrong") && !pdf.check(b""));
        pdf.role = Role::Owner;
        assert!(pdf.check(b"owner") && !pdf.check(b"user"));
        assert_eq!(pdf.hashcat_mode(), Some(10700));
    }

    /// An R2 document made here, with password "ab".
    fn r2() -> Pdf {
        let o: Vec<u8> = (0..32).collect();
        let id = vec![7; 16];
        let draft = Pdf::new(1, 2, 40, -4, true, id.clone(), o.clone(), vec![0; 32], vec![], vec![], None).unwrap();
        let mut u = PAD.to_vec();
        rc4(&draft.file_key(&padded(b"ab"))[..5], &mut u);
        Pdf::new(1, 2, 40, -4, true, id, o, u, vec![], vec![], None).unwrap()
    }

    #[test]
    fn r2_password_and_key_check() {
        let pdf = r2();
        assert!(pdf.check(b"ab") && !pdf.check(b"ac"));
        assert!(pdf.key40_applies());
        let key = pdf.file_key(&padded(b"ab"));
        assert!(pdf.key_check(&key[..5]));
        assert!(!pdf.key_check(&[key[0], key[1], key[2], key[3], key[4] ^ 1]) && !pdf.key_check(&key[..4]));
        assert!(pdf.hash().starts_with("$pdf$1*2*40*-4*1*16*07070707"));
    }

    #[test]
    fn made_targets_open_with_their_passwords() {
        for r in 2..=7 {
            for owner in [false, true] {
                let Kind::Pdf(pdf) = target(r, owner, b"dcba") else { panic!() };
                assert_eq!(pdf.role == Role::Owner, owner, "R{r}");
                assert!(pdf.check(b"dcba") && !pdf.check(b"dcbb"), "R{r} owner={owner}");
                if r >= 5 {
                    let user: &[u8] = if owner { b"" } else { b"dcba" };
                    assert_eq!(pdf.file_key_from_user(user).as_deref(), Some(&TEST_FILE_KEY[..]), "R{r} /UE");
                }
            }
        }
        for r in [2, 3] {
            let Kind::PdfKey(pdf) = key_target(r, b"dcbad") else { panic!() };
            assert!(pdf.key_check(b"dcbad") && !pdf.key_check(b"dcbaa"), "R{r}");
        }
    }

    fn pdf_file(trailer_style: &str) -> Vec<u8> {
        let o = hex(&unescape(DICT1_O));
        let enc = format!("<< /Filter /Standard /V 2 /R 3 /Length 128 /P -1028 /O <{o}> /U ({}) >>", "j\\014\\215>Y\\031\\000\\274jd}\\221\\275\\252\\000\\030\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000");
        let id = hex(&unescape(FILE_ID1));
        let mut f = format!("%PDF-1.6\n%\u{e2}\u{e3}\n1 0 obj\n<< /Type /Catalog >>\nendobj\n7 0 obj\n{enc}\nendobj\n").into_bytes();
        let at = f.len();
        let tail = match trailer_style {
            "table" => format!("xref\n0 1\n0000000000 65535 f \ntrailer\n<< /Size 8 /Root 1 0 R /Encrypt 7 0 R /ID [<{id}> <{id}>] >>\nstartxref\n{at}\n%%EOF\n"),
            _ => format!("8 0 obj\n<< /Type /XRef /Size 9 /W [1 2 1] /Encrypt 7 0 R /ID [<{id}><{id}>] /Length 0 >>\nstream\n\nendstream\nendobj\nstartxref\n{at}\n%%EOF\n"),
        };
        f.extend_from_slice(tail.as_bytes());
        f
    }

    #[test]
    fn reads_trailer_tables_and_xref_streams() {
        for style in ["table", "stream"] {
            let t = analyze_bytes(&pdf_file(style)).unwrap();
            let Some(Kind::Pdf(pdf)) = &t.kind else { panic!("{style}: no PDF kind") };
            assert_eq!((pdf.v, pdf.r, pdf.key_len, pdf.p), (2, 3, 16, -1028));
            assert!(pdf.check(b"123456"), "{style}");
            assert_eq!(t.hashcat_mode, Some(10500));
            // the hash this program writes reads back
            let again = from_hash(t.hash.as_ref().unwrap()).unwrap();
            let Some(Kind::Pdf(back)) = &again.kind else { panic!() };
            assert!(back.check(b"123456"));
        }
    }

    #[test]
    fn r7_is_named_and_its_hash_reads_back() {
        let Kind::Pdf(pdf) = target(7, false, b"dcba") else { panic!() };
        assert_eq!((pdf.v, pdf.r, pdf.key_len), (6, 7, 32));
        assert_eq!(pdf.hashcat_mode(), None);
        assert!(pdf.method().starts_with("AES-256-GCM, Standard security handler R7 (ISO/TS 32003)"), "{}", pdf.method());
        assert!(matches!(pdf.gpu_job(false), GpuJob::R6 { ulen: 0, .. }));
        let hash = pdf.hash();
        assert!(hash.starts_with("$pdf$6*7*256*-4*1*16*"), "{hash}");
        assert_eq!(hash.split('*').count(), 15, "with /OE and /UE");
        let t = from_hash(&hash).unwrap();
        let Some(Kind::Pdf(back)) = &t.kind else { panic!() };
        assert!(back.check(b"dcba") && !back.check(b"dcbb"));
        assert_eq!(back.file_key_from_user(b"dcba").as_deref(), Some(&TEST_FILE_KEY[..]));
        assert!(t.method.contains("R7") && t.hashcat_mode.is_none(), "{}", t.method);
    }

    #[test]
    fn unencrypted_and_unknown_handlers() {
        let plain = analyze_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF").unwrap();
        assert!(plain.kind.is_none() && plain.hash.is_none());
        let pubsec = analyze_bytes(b"%PDF-1.7\ntrailer\n<< /Encrypt << /Filter /Adobe.PubSec /V 4 /R 4 >> >>\n%%EOF").unwrap();
        assert!(pubsec.kind.is_none() && pubsec.note.unwrap().contains("certificate"));
    }

    #[test]
    fn parses_literal_escapes_and_names() {
        let mut p = Parser { b: b"<< /A#20B (x\\(y\\)\\101\\\nz) /N [1 0 R -3 4.5 true] >>", i: 0 };
        let Obj::Dict(d) = p.value(0).unwrap() else { panic!() };
        assert_eq!(get(&d, b"A B"), Some(&Obj::Str(b"x(y)Az".to_vec())));
        assert_eq!(get(&d, b"N"), Some(&Obj::Arr(vec![Obj::Ref(1, 0), Obj::Int(-3), Obj::Real(b"4.5".to_vec()), Obj::Bool(true)])));
    }
}
