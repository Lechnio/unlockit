// Author: Lechnio (https://github.com/Lechnio)
//! PKWARE Strong Encryption (SES, APPNOTE section 7) with a password.
//!
//! Every encrypted file starts with a Decryption Header: an IV, the
//! algorithm, the Encrypted Random Data (ERD) and the password validation
//! data. The password's SHA-1 is stretched to the master key the way
//! CryptoAPI's CryptDeriveKey does it; the master key decrypts the ERD (CBC,
//! its last block a full block of padding), SHA-1(IV + ERD) stretched the same
//! way is the file key, and the file key decrypts the validation data, whose
//! last 4 bytes are the CRC-32 of the rest. The padding block alone rejects a
//! wrong password (64 or 128 bits), the CRC confirms it.
//!
//! This follows 7-Zip's decoder (ZipStrong.cpp), which reads archives made
//! by PKZIP and SecureZIP with AES. 3DES is read the same way with its 8-byte
//! block; no real 3DES archive was at hand to confirm that.

use super::{R, hex, le16, le32, sub};
use aes::cipher::generic_array::GenericArray;
use aes::cipher::{BlockDecrypt, BlockSizeUser, KeyInit};
use sha1::{Digest, Sha1};

const FORMAT: u16 = 3;
const ALG_3DES_168: u16 = 0x6603;
const ALG_3DES_112: u16 = 0x6609;
const ALG_AES_128: u16 = 0x660E;
const ALG_AES_192: u16 = 0x660F;
const ALG_AES_256: u16 = 0x6610;
const FLAG_PASSWORD: u16 = 0x0001;
const FLAG_CERTIFICATES: u16 = 0x0002;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cipher {
    Aes128,
    Aes192,
    Aes256,
    TripleDes168,
    TripleDes112,
}

impl Cipher {
    fn block(self) -> usize {
        match self {
            Cipher::TripleDes168 | Cipher::TripleDes112 => 8,
            _ => 16,
        }
    }
}

/// What the password check needs from one file's Decryption Header.
pub struct Ses {
    pub cipher: Cipher,
    /// The IV as hashed into the file key: the header's, or (when it has
    /// none) the file's CRC-32 and size, 12 bytes.
    pub iv: Vec<u8>,
    /// The Encrypted Random Data, its last block the padding.
    pub erd: Vec<u8>,
    /// The encrypted password validation data, its CRC-32 at the end.
    pub vdata: Vec<u8>,
}

/// A parsed Decryption Header.
pub(super) struct Header {
    pub alg: u16,
    pub bitlen: u16,
    pub flags: u16,
    pub recipients: u32,
    pub iv: Vec<u8>,
    pub erd: Vec<u8>,
    pub vdata: Vec<u8>,
}

pub(super) fn algorithm_name(alg: u16, bitlen: u16) -> String {
    match alg {
        0x6601 => "DES".into(),
        0x6602 | 0x6702 => format!("RC2-{bitlen}"),
        ALG_3DES_168 => "3DES-168".into(),
        ALG_3DES_112 => "3DES-112".into(),
        ALG_AES_128 => "AES-128".into(),
        ALG_AES_192 => "AES-192".into(),
        ALG_AES_256 => "AES-256".into(),
        0x6720 => "Blowfish".into(),
        0x6721 => "Twofish".into(),
        0x6801 => format!("RC4-{bitlen}"),
        _ => format!("unknown algorithm {alg:#06x}"),
    }
}

/// Parses the Decryption Header at the start of a file's data.
pub(super) fn parse(d: &[u8], crc: u32, size: u64) -> R<Header> {
    let iv_size = le16(sub(d, 0, 2)?, 0) as usize;
    let (iv, mut p) = if iv_size == 0 {
        let mut iv = crc.to_le_bytes().to_vec();
        iv.extend_from_slice(&size.to_le_bytes());
        (iv, 2)
    } else {
        (sub(d, 2, iv_size)?.to_vec(), 2 + iv_size)
    };
    let rem_size = le32(sub(d, p, 4)?, 0) as usize;
    p += 4;
    let rem = sub(d, p, rem_size).map_err(|_| "corrupted SES decryption header")?;
    let h = sub(rem, 0, 10)?;
    if le16(h, 0) != FORMAT {
        return Err(format!("unknown SES decryption header format {}", le16(h, 0)));
    }
    let (alg, bitlen, flags, erd_size) = (le16(h, 2), le16(h, 4), le16(h, 6), le16(h, 8) as usize);
    let erd = sub(rem, 10, erd_size)?.to_vec();
    let mut q = 10 + erd_size;
    let recipients = le32(sub(rem, q, 4)?, 0);
    q += 4;
    if recipients > 0 {
        // hash algorithm and size, then each recipient's record (its size first)
        q += 4;
        for _ in 0..recipients {
            q += 2 + le16(sub(rem, q, 2)?, 0) as usize;
        }
    }
    let vsize = le16(sub(rem, q, 2)?, 0) as usize;
    let vdata = sub(rem, q + 2, vsize)?.to_vec();
    Ok(Header { alg, bitlen, flags, recipients, iv, erd, vdata })
}

impl Header {
    /// No password opens it: only the recipients' private keys do.
    pub fn certificates_only(&self) -> bool {
        self.flags & FLAG_PASSWORD == 0 && (self.flags & FLAG_CERTIFICATES != 0 || self.recipients > 0)
    }

    pub fn cipher(&self) -> Option<Cipher> {
        Some(match (self.alg, self.bitlen) {
            (ALG_AES_128, 128) => Cipher::Aes128,
            (ALG_AES_192, 192) => Cipher::Aes192,
            (ALG_AES_256, 256) => Cipher::Aes256,
            (ALG_3DES_168, 168 | 192) => Cipher::TripleDes168,
            (ALG_3DES_112, 112 | 128) => Cipher::TripleDes112,
            _ => return None,
        })
    }

    pub fn details(&self) -> Vec<String> {
        vec![
            format!("IV          : {}", hex(&self.iv)),
            format!("Random data : {} B encrypted", self.erd.len()),
            format!("Validation  : {} B encrypted, CRC-32 inside", self.vdata.len()),
            format!("Flags       : {:#06x}, recipients: {}", self.flags, self.recipients),
        ]
    }

    pub fn into_ses(self) -> R<Ses> {
        let cipher = self.cipher().ok_or("unsupported SES algorithm")?;
        let bs = cipher.block();
        if self.erd.len() < bs || !self.erd.len().is_multiple_of(bs) || self.vdata.len() < 4 || !self.vdata.len().is_multiple_of(bs) {
            return Err("corrupted SES decryption header".into());
        }
        Ok(Ses { cipher, iv: self.iv, erd: self.erd, vdata: self.vdata })
    }
}

/// CryptDeriveKey with SHA-1 for AES and 3DES: the digest XORed into 64
/// bytes of 0x36 and of 0x5C, each hashed, the two hashes concatenated.
pub fn derive_key(digest: &[u8]) -> [u8; 40] {
    let mut key = [0u8; 40];
    for (half, pad) in [(0, 0x36u8), (20, 0x5C)] {
        let mut buf = [pad; 64];
        buf.iter_mut().zip(digest).for_each(|(b, d)| *b ^= d);
        key[half..half + 20].copy_from_slice(&Sha1::digest(buf));
    }
    key
}

/// CBC decryption (no padding removed).
fn cbc<C: BlockDecrypt>(c: &C, iv: &[u8], data: &[u8]) -> Vec<u8> {
    let bs = C::block_size();
    let mut prev = &iv[..bs];
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks_exact(bs) {
        let mut block = GenericArray::clone_from_slice(chunk);
        c.decrypt_block(&mut block);
        out.extend(block.iter().zip(prev).map(|(b, p)| b ^ p));
        prev = chunk;
    }
    out
}

impl Ses {
    /// The CBC IV: the header's IV, zero-padded to a block.
    fn cbc_iv(&self) -> [u8; 16] {
        let mut iv = [0u8; 16];
        let n = self.iv.len().min(16);
        iv[..n].copy_from_slice(&self.iv[..n]);
        iv
    }

    pub fn check(&self, pw: &[u8]) -> bool {
        let master = derive_key(&Sha1::digest(pw));
        match self.cipher {
            Cipher::Aes128 => self.check_with::<aes::Aes128>(&master[..16]),
            Cipher::Aes192 => self.check_with::<aes::Aes192>(&master[..24]),
            Cipher::Aes256 => self.check_with::<aes::Aes256>(&master[..32]),
            Cipher::TripleDes168 => self.check_with::<des::TdesEde3>(&master[..24]),
            Cipher::TripleDes112 => self.check_with::<des::TdesEde2>(&master[..16]),
        }
    }

    fn check_with<C: BlockDecrypt + KeyInit>(&self, master: &[u8]) -> bool {
        let bs = <C as BlockSizeUser>::block_size();
        let iv = self.cbc_iv();
        let cipher = C::new_from_slice(master).expect("key length");
        // the ERD's last block: a full block of padding
        let n = self.erd.len();
        let prev = if n >= 2 * bs { &self.erd[n - 2 * bs..n - bs] } else { &iv[..bs] };
        if cbc(&cipher, prev, &self.erd[n - bs..]).iter().any(|&b| b as usize != bs) {
            return false;
        }
        let random = cbc(&cipher, &iv, &self.erd[..n - bs]);
        let mut sha = Sha1::new();
        sha.update(&self.iv);
        sha.update(&random);
        let file_key = derive_key(&sha.finalize());
        let cipher = C::new_from_slice(&file_key[..master.len()]).expect("key length");
        let v = cbc(&cipher, &iv, &self.vdata);
        let (data, crc) = v.split_at(v.len() - 4);
        crc32fast::hash(data) == u32::from_le_bytes(crc.try_into().unwrap())
    }
}
