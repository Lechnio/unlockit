// Author: Lechnio (https://github.com/Lechnio)
//! End-to-end tests of the ZIP compression methods and PKWARE Strong
//! Encryption: synthetic archives are written to the temp directory with
//! encoders of their own (the reference crates where there are any), then
//! analyzed and searched like a user's file.

use super::zip_methods::{self, BZIP2, DEFLATE64, LZMA, PPMD, XZ, ZSTD};
use super::zip_ses::{Cipher, derive_key};
use super::{Kind, Options, Target};
use crate::candidates::Mask;
use crate::state::{Control, Outcome};
use aes::cipher::generic_array::GenericArray;
use aes::cipher::{BlockEncrypt, BlockSizeUser, KeyInit};
use sha1::{Digest, Sha1};
use std::io::Write;

const PASSWORD: &[u8] = b"dcba";

fn small_mask() -> Mask {
    Mask { charset: b"abcd".to_vec(), min: 1, max: 4 }
}

/// Text-like data that compresses, with some noise.
fn sample(n: usize, seed: u32) -> Vec<u8> {
    let words: [&[u8]; 8] = [b"lorem ", b"ipsum ", b"dolor ", b"sit ", b"amet, ", b"consectetur ", b"adipiscing ", b"elit.\n"];
    let mut x = seed;
    let mut out = vec![];
    while out.len() < n {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
        out.extend_from_slice(words[(x >> 16) as usize % 8]);
        if x & 0x700 == 0 {
            out.push((x >> 24) as u8);
        }
    }
    out.truncate(n);
    out
}

fn random(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}

// ------------------------------------------------------------------ encoders

/// Data that needs Deflate64: matches farther than 32 KB (distance codes 30
/// and 31) and longer than 258 bytes (length code 285 with 16 extra bits).
pub fn deflate64_sample() -> Vec<u8> {
    let r = random(40_000, 7);
    let mut d = r.clone();
    d.extend(random(15_000, 8));
    d.extend_from_slice(&r[..4000]); // distance 55000: code 31
    d.extend_from_slice(&r[1000..6000]); // distance 58000 - 1000: code 31
    d.extend(std::iter::repeat_n(b'a', 70_000)); // lengths up to 65538
    d.extend_from_slice(&r[..3000]); // too far back: literals
    d.extend(sample(5000, 3));
    d.extend_from_slice(&r[20_000..21_000]); // past 64 KB: literals
    d
}

struct BitOut {
    out: Vec<u8>,
    buf: u64,
    n: u32,
}

impl BitOut {
    fn put(&mut self, v: u32, n: u32) {
        self.buf |= (v as u64) << self.n;
        self.n += n;
        while self.n >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.n -= 8;
        }
    }
    /// A Huffman code, most significant bit first.
    fn code(&mut self, code: u32, len: u32) {
        let rev = (0..len).fold(0, |r, i| r | ((code >> (len - 1 - i)) & 1) << i);
        self.put(rev, len);
    }
    fn literal_length(&mut self, sym: u32) {
        match sym {
            0..144 => self.code(0x30 + sym, 8),
            144..256 => self.code(0x190 + sym - 144, 9),
            256..280 => self.code(sym - 256, 7),
            _ => self.code(0xC0 + sym - 280, 8),
        }
    }
}

/// A Deflate64 stream of one fixed-Huffman block, greedy matching on 3-byte strings.
pub fn deflate64(data: &[u8]) -> Vec<u8> {
    const LBASE: [u32; 28] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227];
    const LEXT: [u32; 28] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5];
    let dbase: Vec<u32> = (0..32).map(|c| if c < 4 { c + 1 } else { (2 + (c & 1)) << ((c / 2) - 1) | 1 }).collect();
    let dext = |c: u32| if c < 4 { 0 } else { c / 2 - 1 };
    let mut bits = BitOut { out: vec![], buf: 0, n: 0 };
    bits.put(1, 1); // final
    bits.put(1, 2); // fixed Huffman
    let mut last = std::collections::HashMap::new();
    let mut i = 0;
    while i < data.len() {
        let key = data.get(i..i + 3).map(|k| u32::from_le_bytes([k[0], k[1], k[2], 0]));
        let found = key.and_then(|k| last.insert(k, i)).filter(|&p| i - p <= 65536);
        let len = found.map_or(0, |p| (0..data.len() - i).take_while(|&j| data[p + j] == data[i + j]).take(65538).count());
        if len < 3 {
            bits.literal_length(data[i] as u32);
            i += 1;
            continue;
        }
        let dist = (i - found.unwrap()) as u32;
        if len <= 257 {
            let c = LBASE.iter().rposition(|&b| b as usize <= len).unwrap();
            bits.literal_length(257 + c as u32);
            bits.put(len as u32 - LBASE[c], LEXT[c]);
        } else {
            bits.literal_length(285);
            bits.put(len as u32 - 3, 16);
        }
        let c = dbase.iter().rposition(|&b| b <= dist).unwrap() as u32;
        bits.code(c, 5);
        bits.put(dist - dbase[c as usize], dext(c));
        i += len;
    }
    bits.literal_length(256);
    bits.put(0, 7);
    bits.out
}

fn compress(method: u16, plain: &[u8]) -> Vec<u8> {
    match method {
        0 => plain.to_vec(),
        8 => {
            let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            e.write_all(plain).unwrap();
            e.finish().unwrap()
        }
        DEFLATE64 => deflate64(plain),
        BZIP2 => {
            let mut e = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::best());
            e.write_all(plain).unwrap();
            e.finish().unwrap()
        }
        LZMA => {
            // LZMA SDK version 9.20, properties size 5, then properties and stream
            let mut out = vec![9, 20, 5, 0];
            let options = lzma_rs::compress::Options { unpacked_size: lzma_rs::compress::UnpackedSize::SkipWritingToHeader };
            lzma_rs::lzma_compress_with_options(&mut &plain[..], &mut out, &options).unwrap();
            out
        }
        XZ => {
            let mut out = vec![];
            lzma_rs::xz_compress(&mut &plain[..], &mut out).unwrap();
            out
        }
        ZSTD => ruzstd::encoding::compress_to_vec(plain, ruzstd::encoding::CompressionLevel::Fastest),
        PPMD => {
            let (order, mem_mb, restore) = (6u32, 16u32, 0u32);
            let header = ((order - 1) | ((mem_mb - 1) << 4) | (restore << 12)) as u16;
            let mut e = ppmd_rust::Ppmd8Encoder::new(header.to_le_bytes().to_vec(), order, mem_mb << 20, restore.into()).unwrap();
            e.write_all(plain).unwrap();
            e.finish(true).unwrap()
        }
        m => super::zip_legacy::tests::compress(m, plain),
    }
}

fn crc_byte(crc: u32, c: u8) -> u32 {
    let mut h = crc32fast::Hasher::new_with_initial(!crc);
    h.update(&[c]);
    !h.finalize()
}

/// ZipCrypto: the 12-byte header (its last byte the CRC's high byte), then the data.
fn zipcrypto_encrypt(password: &[u8], crc: u32, data: &[u8], seed: u32) -> Vec<u8> {
    let mut stream = random(11, seed);
    stream.push((crc >> 24) as u8);
    stream.extend_from_slice(data);
    let mut k = (0x1234_5678u32, 0x2345_6789u32, 0x3456_7890u32);
    let update = |c: u8, k: &mut (u32, u32, u32)| {
        k.0 = crc_byte(k.0, c);
        k.1 = k.1.wrapping_add(k.0 & 0xff).wrapping_mul(134_775_813).wrapping_add(1);
        k.2 = crc_byte(k.2, (k.1 >> 24) as u8);
    };
    password.iter().for_each(|&c| update(c, &mut k));
    stream
        .iter()
        .map(|&p| {
            let t = (k.2 | 2) & 0xffff;
            let c = p ^ ((t.wrapping_mul(t ^ 1) >> 8) as u8);
            update(p, &mut k);
            c
        })
        .collect()
}

fn cbc_encrypt<C: BlockEncrypt + KeyInit>(key: &[u8], iv: &[u8], data: &[u8]) -> Vec<u8> {
    let c = C::new_from_slice(key).unwrap();
    let bs = <C as BlockSizeUser>::block_size();
    let mut prev = iv[..bs].to_vec();
    let mut out = vec![];
    for chunk in data.chunks_exact(bs) {
        let mut block = GenericArray::clone_from_slice(&chunk.iter().zip(&prev).map(|(a, b)| a ^ b).collect::<Vec<_>>());
        c.encrypt_block(&mut block);
        prev = block.to_vec();
        out.extend_from_slice(&block);
    }
    out
}

fn ses_encrypt(cipher: Cipher, key: &[u8], iv: &[u8], data: &[u8]) -> Vec<u8> {
    match cipher {
        Cipher::Aes128 => cbc_encrypt::<aes::Aes128>(key, iv, data),
        Cipher::Aes192 => cbc_encrypt::<aes::Aes192>(key, iv, data),
        Cipher::Aes256 => cbc_encrypt::<aes::Aes256>(key, iv, data),
        Cipher::TripleDes168 => cbc_encrypt::<des::TdesEde3>(key, iv, data),
        Cipher::TripleDes112 => cbc_encrypt::<des::TdesEde2>(key, iv, data),
    }
}

/// (algorithm id, bit length, key bytes, block bytes)
fn ses_params(cipher: Cipher) -> (u16, u16, usize, usize) {
    match cipher {
        Cipher::Aes128 => (0x660E, 128, 16, 16),
        Cipher::Aes192 => (0x660F, 192, 24, 16),
        Cipher::Aes256 => (0x6610, 256, 32, 16),
        Cipher::TripleDes168 => (0x6603, 168, 24, 8),
        Cipher::TripleDes112 => (0x6609, 112, 16, 8),
    }
}

/// A file's data under PKWARE Strong Encryption: the Decryption Header, then
/// the data encrypted with the file key (PKCS#7-padded).
fn ses_file(password: &[u8], cipher: Cipher, flags: u16, header_iv: bool, crc: u32, plain: &[u8], seed: u32) -> Vec<u8> {
    let (alg, bitlen, klen, bs) = ses_params(cipher);
    let iv = if header_iv {
        random(16, seed)
    } else {
        let mut iv = crc.to_le_bytes().to_vec();
        iv.extend_from_slice(&(plain.len() as u64).to_le_bytes());
        iv
    };
    let mut cbc_iv = iv.clone();
    cbc_iv.resize(16, 0);
    let master = derive_key(&Sha1::digest(password));
    let random_data = random(2 * bs, seed + 1);
    let mut erd_plain = random_data.clone();
    erd_plain.extend(std::iter::repeat_n(bs as u8, bs));
    let erd = ses_encrypt(cipher, &master[..klen], &cbc_iv, &erd_plain);
    let mut sha = Sha1::new();
    sha.update(&iv);
    sha.update(&random_data);
    let file_key = derive_key(&sha.finalize());
    let mut v = random(2 * bs - 4, seed + 2);
    v.extend_from_slice(&crc32fast::hash(&v).to_le_bytes());
    let vdata = ses_encrypt(cipher, &file_key[..klen], &cbc_iv, &v);

    let mut rem = vec![];
    for x in [3u16, alg, bitlen, flags, erd.len() as u16] {
        rem.extend_from_slice(&x.to_le_bytes());
    }
    rem.extend_from_slice(&erd);
    rem.extend_from_slice(&0u32.to_le_bytes()); // no recipients
    rem.extend_from_slice(&(vdata.len() as u16).to_le_bytes());
    rem.extend_from_slice(&vdata);

    let mut out = vec![];
    if header_iv {
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(&iv);
    } else {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&(rem.len() as u32).to_le_bytes());
    out.extend(rem);
    let mut padded = plain.to_vec();
    let pad = bs - plain.len() % bs;
    padded.extend(std::iter::repeat_n(pad as u8, pad));
    out.extend(ses_encrypt(cipher, &file_key[..klen], &cbc_iv, &padded));
    out
}

struct Entry {
    name: String,
    flags: u16,
    method: u16,
    crc: u32,
    usize: u32,
    data: Vec<u8>,
}

/// The general purpose flags `compress` packs a method with (encryption added).
fn flags_of(method: u16) -> u16 {
    use super::zip_legacy::{IMPLODE, IMPLODE_8K, IMPLODE_LITERALS};
    1 | if method == IMPLODE { IMPLODE_8K | IMPLODE_LITERALS } else { 0 }
}

fn zipcrypto_entry(name: &str, method: u16, plain: &[u8], seed: u32) -> Entry {
    let crc = crc32fast::hash(plain);
    let data = zipcrypto_encrypt(PASSWORD, crc, &compress(method, plain), seed);
    Entry { name: name.into(), flags: flags_of(method), method, crc, usize: plain.len() as u32, data }
}

/// Local headers and data, then the central directory (random bytes in its
/// place when `encrypted_directory`) and its end record.
fn zip_bytes(entries: &[Entry], encrypted_directory: bool) -> Vec<u8> {
    let mut out = vec![];
    let mut cd = vec![];
    for e in entries {
        let offset = out.len() as u32;
        let fields = |out: &mut Vec<u8>| {
            for x in [e.flags, e.method, 0, 0x5821] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for x in [e.crc, e.data.len() as u32, e.usize] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
        };
        let version: u16 = if e.flags & 0x40 != 0 { 62 } else { 63 };
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&version.to_le_bytes());
        fields(&mut out);
        out.extend_from_slice(e.name.as_bytes());
        out.extend_from_slice(&e.data);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&version.to_le_bytes());
        cd.extend_from_slice(&version.to_le_bytes());
        fields(&mut cd);
        cd.extend_from_slice(&[0; 6]); // comment length, disk, internal attributes
        cd.extend_from_slice(&0x20u32.to_le_bytes()); // external attributes
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(e.name.as_bytes());
    }
    if encrypted_directory {
        cd = random(cd.len(), 99);
    }
    let cd_offset = out.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(b"PK\x05\x06\0\0\0\0");
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn analyze(name: &str, bytes: &[u8]) -> Target {
    // unique per call: tests running in parallel may analyze archives of the same name
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("unlockit-test-{}-{n}-{name}.zip", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let t = super::analyze(&path, Options { trust_extensions: true });
    let _ = std::fs::remove_file(&path);
    t.unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// ZipCrypto archives whose test file has each method; `files` = how many encrypted files.
fn zipcrypto_archive(method: u16, files: usize) -> Kind {
    let plain = |i: usize| {
        let mut p = sample(3000 + 500 * i, i as u32 + 1);
        if method == DEFLATE64 {
            // Deflate64's long length code right at the start, where the GPU filter reads
            p.splice(0..0, std::iter::repeat_n(b'z', 30_000));
        }
        p
    };
    let entries: Vec<Entry> = (0..files).map(|i| zipcrypto_entry(&format!("file{i}.txt"), method, &plain(i), i as u32)).collect();
    let t = analyze(&format!("m{method}-{files}"), &zip_bytes(&entries, false));
    assert!(t.details.iter().any(|d| d.contains(&format!("method {method} ({}", zip_methods::name(method).unwrap()))), "{:?}", t.details);
    assert!(!t.details.iter().any(|d| d.contains("Verification: weak")), "{:?}", t.details);
    t.kind.unwrap()
}

fn methods() -> Vec<u16> {
    let mut m = vec![DEFLATE64, BZIP2, LZMA, XZ, ZSTD, PPMD];
    m.extend((1..=6).filter(|&m| super::zip_legacy::supports(m)));
    m
}

fn assert_found(out: Outcome, ctl: &Control, what: &str) {
    match out {
        Outcome::Found(pw) => assert_eq!(pw.as_bytes(), PASSWORD, "{what}"),
        _ => panic!("{what}: not found"),
    }
    assert_eq!(ctl.possible.take().1, 0, "{what}: a wrong password matched");
}

#[test]
fn zipcrypto_methods_are_unpacked() {
    for method in methods() {
        let plain = sample(20_000, method as u32);
        let (packed, flags, unp, crc) = (compress(method, &plain), flags_of(method), plain.len() as u64, crc32fast::hash(&plain));
        assert!(zip_methods::unpacks_to(method, flags, &packed[..], unp, crc), "method {method}");
        assert!(!zip_methods::unpacks_to(method, flags, &packed[..], unp, crc ^ 1), "method {method}");
        assert!(!zip_methods::unpacks_to(method, flags, &packed[..], unp - 1, crc), "method {method}");
        let probe = zip_methods::probe(method, plain.len() as u64);
        assert!(zip_methods::probe_matches(&probe, &compress(method, &plain)), "method {method}: probe");
    }
}

#[test]
fn zipcrypto_methods_on_cpu() {
    for method in methods() {
        for files in [1, 3] {
            let kind = zipcrypto_archive(method, files);
            let Kind::ZipCrypto { files: f } = &kind else { panic!("method {method}: not ZipCrypto") };
            assert_eq!(f[0].method, method);
            assert!(crate::check::match_is_conclusive(&kind), "method {method}");
            assert!(crate::check::check(&kind, PASSWORD), "method {method}");
            let ctl = Control::default();
            assert_found(crate::cpu::run_mask(&kind, &small_mask(), 4, &ctl, None), &ctl, &format!("method {method}, {files} files"));
        }
    }
}

/// Wrong passwords that pass the check byte (1 in 256) must fail the unpack.
#[test]
fn zipcrypto_methods_reject_wrong_passwords() {
    for method in methods() {
        let kind = zipcrypto_archive(method, 1);
        let Kind::ZipCrypto { files } = &kind else { unreachable!() };
        let check_byte_passes = (0..20_000u32).filter(|i| {
            let pw = format!("x{i}");
            crate::check::check(&kind, pw.as_bytes())
        });
        assert_eq!(check_byte_passes.count(), 0, "method {method}");
        assert!(files[0].data.len() > 12);
    }
}

#[test]
fn test_file_prefers_a_compressed_file_to_a_stored_one() {
    let entries = [zipcrypto_entry("a.bin", 0, &sample(500, 1), 1), zipcrypto_entry("b.txt", BZIP2, &sample(9000, 2), 2)];
    let t = analyze("mixed", &zip_bytes(&entries, false));
    let Some(Kind::ZipCrypto { files }) = &t.kind else { panic!() };
    assert_eq!(files[0].method, BZIP2);
}

fn ses_archive(cipher: Cipher, flags: u16, header_iv: bool, encrypted_directory: bool) -> Target {
    let entries: Vec<Entry> = (0..2)
        .map(|i| {
            let plain = sample(1000 + 100 * i, i as u32);
            let crc = crc32fast::hash(&plain);
            let data = ses_file(PASSWORD, cipher, flags, header_iv, crc, &plain, 10 + i as u32);
            Entry { name: format!("f{i}.txt"), flags: 0x41, method: 0, crc, usize: plain.len() as u32, data }
        })
        .collect();
    analyze(&format!("ses-{cipher:?}-{flags}-{header_iv}-{encrypted_directory}"), &zip_bytes(&entries, encrypted_directory))
}

#[test]
fn ses_on_cpu() {
    let ciphers = [Cipher::Aes128, Cipher::Aes192, Cipher::Aes256, Cipher::TripleDes168, Cipher::TripleDes112];
    for cipher in ciphers {
        for (header_iv, encrypted_directory) in [(true, false), (false, false), (true, true)] {
            let what = format!("{cipher:?} iv {header_iv} encrypted directory {encrypted_directory}");
            let t = ses_archive(cipher, 1, header_iv, encrypted_directory);
            assert!(t.method.contains("Strong Encryption"), "{what}");
            let kind = t.kind.unwrap_or_else(|| panic!("{what}: {:?}", t.note));
            assert!(crate::check::check(&kind, PASSWORD), "{what}");
            assert!(!crate::check::check(&kind, b"dcbA"), "{what}");
            let ctl = Control::default();
            assert_found(crate::cpu::run_mask(&kind, &small_mask(), 4, &ctl, None), &ctl, &what);
        }
    }
}

#[test]
fn ses_certificates_only_has_no_password() {
    let t = ses_archive(Cipher::Aes256, 2, true, false);
    assert!(t.kind.is_none());
    assert!(t.note.unwrap().contains("no password"));
}

/// GPU: every method's kernel filter lets the password through, and nothing else is found.
#[test]
#[ignore]
fn gpu_finds_zipcrypto_methods() {
    let apis: Vec<_> = [crate::gpu::Api::Cuda, crate::gpu::Api::Opencl].into_iter().filter(|&a| crate::gpu::available(a)).collect();
    assert!(!apis.is_empty(), "no GPU API available");
    for api in apis {
        for method in methods() {
            for files in [1, 2] {
                let kind = zipcrypto_archive(method, files);
                let what = format!("{api:?} method {method}, {files} files");
                if let Some(reason) = crate::gpu::unsupported_reason(&kind, &small_mask()) {
                    assert!(files == 1 && !matches!(zip_methods::gpu_filter(method), zip_methods::GpuFilter::Probe { strong: true }), "{what}: {reason}");
                    continue;
                }
                let ctl = Control::default();
                let out = crate::gpu::run_mask(&kind, &small_mask(), api, &ctl, None).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_found(out, &ctl, &what);
            }
        }
    }
}
