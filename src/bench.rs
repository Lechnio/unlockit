// Author: Lechnio (https://github.com/Lechnio)
//! End-to-end tests and throughput benchmarks on synthetic targets.
//! Tests:      cargo test --release
//! GPU tests:  cargo test --release gpu_finds -- --ignored --test-threads=1
//! Benchmarks: cargo test --release bench_all -- --ignored --nocapture
//!   BENCH_ONLY=<name part>  only some formats
//!   BENCH_GPU_ONLY=1        skip the CPU
//!   BENCH_GPU_SECONDS=<s>   minimum GPU run (default 10)
//!   BENCH_GPU_API=cuda|opencl  one GPU API (default: auto)
//!   BENCH_LEN=<n>           one password length instead of growing ones

use crate::archive::Kind;
use crate::candidates::Mask;
use crate::state::{Control, Outcome};
use std::time::Instant;

/// Uppercase only, so the targets' lowercase password is never hit and every
/// run tests the whole mask.
fn bench_mask(len: usize) -> Mask {
    Mask { charset: (b'A'..=b'Z').collect(), min: len, max: len }
}

/// The shortest length whose mask takes at least `seconds` at `rate`.
fn len_for(rate: f64, seconds: f64) -> usize {
    (1..=12).find(|&l| 26f64.powi(l as i32) >= rate * seconds).unwrap_or(12)
}

/// Runs `attack` on growing masks until one takes at least `min_seconds`, so
/// that start-up (threads, OpenCL context, kernel build) is a small share; returns H/s.
fn rate(min_seconds: f64, mut attack: impl FnMut(&Mask) -> Outcome) -> f64 {
    // a fixed length compares runs exactly (for 7z and RAR 3.x the cost depends on it)
    if let Some(len) = std::env::var("BENCH_LEN").ok().and_then(|l| l.parse().ok()) {
        let mask = bench_mask(len);
        let t = Instant::now();
        assert!(matches!(attack(&mask), Outcome::Exhausted));
        return mask.total() as f64 / t.elapsed().as_secs_f64();
    }
    let mut len = 1;
    loop {
        let mask = bench_mask(len);
        let t = Instant::now();
        assert!(matches!(attack(&mask), Outcome::Exhausted));
        let seconds = t.elapsed().as_secs_f64();
        let rate = mask.total() as f64 / seconds;
        if seconds >= min_seconds || len >= 12 {
            return rate;
        }
        len = len_for(rate, min_seconds * 1.2).max(len + 1);
    }
}

/// `every_format` with the archivers' default key-derivation costs (the
/// tests use cheaper ones to stay fast).
fn realistic_formats() -> Vec<(&'static str, Kind)> {
    every_format()
        .into_iter()
        .map(|(name, kind)| match name {
            "rar5" => ("rar5-kdf15", targets::rar5_kdf(15)),
            "7z" => ("7z-kdf19", targets::sevenzip(19)),
            "zipcrypto-store" => ("zipcrypto-store1k", targets::zip_crypto_sized(false, 1024)),
            _ => (name, kind),
        })
        .collect()
}

/// Writes the benchmark targets as hashcat hashes into `$HASH_OUT/<name>.hash`
/// (with the hashcat mode in the first line's file name), for comparisons.
#[test]
#[ignore]
fn export_hashcat_hashes() {
    use crate::archive::hex;
    let dir = std::path::PathBuf::from(std::env::var("HASH_OUT").expect("HASH_OUT"));
    for (name, kind) in realistic_formats() {
        let (mode, hash) = match &kind {
            Kind::Rar5 { salt, kdf, check } => (13000, format!("$rar5$16${}${kdf}${}$8${}", hex(salt), hex(&[0; 16]), hex(check))),
            Kind::Rar3Hp { salt, enc } => (12500, format!("$RAR3$*0*{}*{}", hex(salt), hex(enc))),
            Kind::Rar3File { salt, data, crc, unp_size, .. } => {
                (23700, format!("$RAR3$*1*{}*{}*{}*{unp_size}*1*{}*30", hex(salt), hex(&crc.to_le_bytes()), data.len(), hex(data)))
            }
            Kind::ZipAes { salt, klen, verifier, enc, auth } => {
                let strength = klen / 8 - 1;
                (13600, format!("$zip2$*0*{strength}*0*{}*{}*{:x}*{}*{}*$/zip2$", hex(salt), hex(verifier), enc.len(), hex(enc), hex(auth)))
            }
            Kind::SevenZip(sz) => (11600, sz.hash().unwrap()),
            Kind::ZipCrypto { .. } | Kind::ZipSes(_) | Kind::Pdf(_) | Kind::PdfKey(_) | Kind::RarOld(_) => continue,
        };
        std::fs::write(dir.join(format!("{name}.{mode}.hash")), hash + "\n").unwrap();
    }
}

/// `BENCH_ONLY=rar3` limits the run to formats whose name contains it.
#[test]
#[ignore]
fn bench_all() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let only = std::env::var("BENCH_ONLY").unwrap_or_default();
    let skip_cpu = std::env::var("BENCH_GPU_ONLY").is_ok();
    let gpu_seconds = std::env::var("BENCH_GPU_SECONDS").ok().and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let api = match std::env::var("BENCH_GPU_API").as_deref() {
        Ok("cuda") => crate::gpu::Api::Cuda,
        Ok("opencl") => crate::gpu::Api::Opencl,
        _ => crate::gpu::Api::Auto,
    };
    println!("{:<16} {:>16} {:>16}", "format", "CPU H/s", "GPU H/s");
    for (name, kind) in realistic_formats().into_iter().filter(|(n, _)| n.contains(&only)) {
        let ctl = Control::default();
        let cpu = if skip_cpu { 0.0 } else { rate(3.0, |m| crate::cpu::run_mask(&kind, m, threads, &ctl, None)) };
        let gpu = match crate::gpu::unsupported_reason(&kind, &bench_mask(1)) {
            None => format!("{:.0}", rate(gpu_seconds, |m| crate::gpu::run_mask(&kind, m, api, &ctl, None).expect("GPU"))),
            Some(_) => "-".into(),
        };
        println!("BENCH {name:<16} {cpu:>16.0} {gpu:>16}");
    }
}

// ------------------------------------------------------------------ end-to-end

const PASSWORD: &[u8] = b"dcba";

/// Targets for `PASSWORD`, built with the reference crates rather than the
/// code under test.
mod targets {
    use super::PASSWORD;
    use crate::archive::{Kind, ZcFile};
    use aes::cipher::{BlockEncrypt, KeyInit};
    use hmac::{Hmac, Mac};

    pub fn rar5() -> Kind {
        rar5_kdf(10)
    }

    /// WinRAR's default is `kdf` = 15 (2^15 iterations).
    pub fn rar5_kdf(kdf: u8) -> Kind {
        let salt = [7u8; 16];
        let mut dk = [0u8; 32];
        pbkdf2::pbkdf2_hmac::<sha2::Sha256>(PASSWORD, &salt, (1 << kdf) + 32, &mut dk);
        let mut check = [0u8; 8];
        for (i, b) in dk.iter().enumerate() {
            check[i % 8] ^= b;
        }
        Kind::Rar5 { salt, kdf, check }
    }

    /// `klen` = 16, 24 or 32 (AES-128/192/256); the salt is half the key length.
    pub fn zip_aes(klen: usize) -> Kind {
        let (salt, enc) = (vec![3u8; klen / 2], b"some encrypted bytes".to_vec());
        let mut dk = vec![0u8; 2 * klen + 2];
        pbkdf2::pbkdf2_hmac::<sha1::Sha1>(PASSWORD, &salt, 1000, &mut dk);
        let mut mac = <Hmac<sha1::Sha1> as Mac>::new_from_slice(&dk[klen..2 * klen]).unwrap();
        mac.update(&enc);
        let auth = mac.finalize().into_bytes()[..10].try_into().unwrap();
        Kind::ZipAes { salt, klen, verifier: [dk[2 * klen], dk[2 * klen + 1]], enc, auth }
    }

    /// A 7z block stored (Copy) behind AES-256-CBC, key derived with a plain
    /// SHA-256 loop rather than kdf.rs. `cycles` = 2^cycles KDF rounds.
    pub fn sevenzip(cycles: u8) -> Kind {
        use sha2::Digest;
        let plain = b"7-Zip test data, not compressed".to_vec();
        let mut h = sha2::Sha256::new();
        let utf16: Vec<u8> = PASSWORD.iter().flat_map(|&c| [c, 0]).collect();
        for i in 0..1u64 << cycles {
            h.update(&utf16);
            h.update(i.to_le_bytes());
        }
        let key: [u8; 32] = h.finalize().into();
        let iv = [9u8; 16];
        let mut padded = plain.clone();
        padded.resize(plain.len().div_ceil(16) * 16, 0);
        let cipher = aes::Aes256::new(&key.into());
        let (mut prev, mut data) = (iv, vec![]);
        for chunk in padded.as_chunks::<16>().0 {
            let mut block = aes::Block::from(*chunk);
            block.iter_mut().zip(prev).for_each(|(b, p)| *b ^= p);
            cipher.encrypt_block(&mut block);
            prev = block.into();
            data.extend_from_slice(&block);
        }
        Kind::SevenZip(Box::new(crate::sevenzip::SevenZip::stored(cycles, vec![], iv, data, plain.len() as u64, crc32fast::hash(&plain))))
    }

    /// A stored 4000-byte file, AES-128-CBC with the RAR 3.x key and IV.
    pub fn rar3_file() -> Kind {
        let salt = [2u8; 8];
        let (key, iv) = crate::kdf::tests::rar3_kdf_reference(PASSWORD, &salt);
        let plain: Vec<u8> = (0..4000u32).map(|i| (i * 7 % 251) as u8).collect();
        let crc = crc32fast::hash(&plain);
        let mut padded = plain.clone();
        padded.resize(plain.len().div_ceil(16) * 16, 0);
        let cipher = aes::Aes128::new(&key.into());
        let mut prev = iv;
        let mut data = vec![];
        for chunk in padded.as_chunks::<16>().0 {
            let mut block = aes::Block::from(*chunk);
            block.iter_mut().zip(prev).for_each(|(b, p)| *b ^= p);
            cipher.encrypt_block(&mut block);
            prev = block.into();
            data.extend_from_slice(&block);
        }
        Kind::Rar3File { salt, data, crc, unp_size: plain.len() as u64, known_start: vec![], file: Default::default() }
    }

    /// A synthetic RAR 4 archive with one 20 KB text file: RAR 2.9 compressed, or under an old cipher.
    pub fn rar4_archive(how: crate::archive::rar4_tests::How) -> Kind {
        use crate::archive::rar4_tests::{TestFile, target, text};
        let plain = text(20_000);
        target(&[TestFile { name: "notes.txt", plain: &plain, how }], PASSWORD).kind.expect("checkable")
    }

    pub fn rar3_hp() -> Kind {
        let salt = [1u8; 8];
        let (key, iv) = crate::kdf::tests::rar3_kdf_reference(PASSWORD, &salt);
        let mut block = [0u8; 16];
        block[..7].copy_from_slice(&[0xc4, 0x3d, 0x7b, 0x00, 0x40, 0x07, 0x00]);
        block.iter_mut().zip(iv).for_each(|(b, v)| *b ^= v);
        let mut block = aes::Block::from(block);
        aes::Aes128::new(&key.into()).encrypt_block(&mut block);
        Kind::Rar3Hp { salt, enc: block.into() }
    }

    /// `deflate`: a ~300 KB deflated file (the streaming path), else a short stored one.
    pub fn zip_crypto(deflate: bool) -> Kind {
        zip_crypto_sized(deflate, if deflate { 300_000 } else { 13 })
    }

    /// A ZipCrypto file of `size` uncompressed bytes.
    pub fn zip_crypto_sized(deflate: bool, size: u32) -> Kind {
        zip_crypto_for(PASSWORD, deflate, size)
    }

    pub fn zip_crypto_for(password: &[u8], deflate: bool, size: u32) -> Kind {
        let plain: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 & 0x3f).collect();
        zip_crypto_of(password, deflate, &plain)
    }

    pub fn deflated(plain: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(plain).unwrap();
        e.finish().unwrap()
    }

    /// A ZipCrypto file holding `plain`.
    pub fn zip_crypto_of(password: &[u8], deflate: bool, plain: &[u8]) -> Kind {
        let crc = crc32fast::hash(plain);
        let body = if deflate { deflated(plain) } else { plain.to_vec() };
        let mut stream = vec![0x11u8; 11];
        stream.push((crc >> 24) as u8);
        stream.extend_from_slice(&body);
        let (mut k0, mut k1, mut k2) = (0x1234_5678u32, 0x2345_6789u32, 0x3456_7890u32);
        let update = |c: u8, k0: &mut u32, k1: &mut u32, k2: &mut u32| {
            *k0 = crc_byte(*k0, c);
            *k1 = k1.wrapping_add(*k0 & 0xff).wrapping_mul(134_775_813).wrapping_add(1);
            *k2 = crc_byte(*k2, (*k1 >> 24) as u8);
        };
        for &c in password {
            update(c, &mut k0, &mut k1, &mut k2);
        }
        let data = stream
            .iter()
            .map(|&p| {
                let t = (k2 | 2) & 0xffff;
                let c = p ^ ((t.wrapping_mul(t ^ 1) >> 8) as u8);
                update(p, &mut k0, &mut k1, &mut k2);
                c
            })
            .collect();
        let method = if deflate { 8 } else { 0 };
        let file = ZcFile { data, check_byte: (crc >> 24) as u8, crc, method, flags: 1, unp_size: plain.len() as u64, known_start: vec![] };
        Kind::ZipCrypto { files: vec![file] }
    }

    fn crc_byte(crc: u32, c: u8) -> u32 {
        let mut h = crc32fast::Hasher::new_with_initial(!crc);
        h.update(&[c]);
        !h.finalize()
    }
}

fn small_mask() -> Mask {
    Mask { charset: b"abcd".to_vec(), min: 1, max: 4 }
}

/// A stored ZipCrypto file whose first bytes are given as known.
fn with_known_start(start: &[u8]) -> Kind {
    let mut kind = targets::zip_crypto_sized(false, 1024);
    if let Kind::ZipCrypto { files } = &mut kind {
        files[0].known_start = start.to_vec();
    }
    kind
}

/// The first bytes of `targets::zip_crypto_sized`'s content.
fn synthetic_start() -> Vec<u8> {
    (0..8u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 & 0x3f).collect()
}

#[test]
fn known_start_on_cpu() {
    let ctl = Control::default();
    let run = |kind: &Kind| crate::cpu::run_mask(kind, &small_mask(), 4, &ctl, None);
    assert_found(run(&with_known_start(&synthetic_start())), &ctl);
    assert!(matches!(run(&with_known_start(b"%PDF-")), Outcome::Exhausted));
    assert_eq!(ctl.possible.take().1, 0, "a wrong header must reject the password");

    // RAR 3.x stored file: its content starts 00 07 0E 15 (see targets::rar3_file)
    for (start, found) in [(vec![0u8, 7, 14, 21], true), (b"%PDF-".to_vec(), false)] {
        let mut kind = targets::rar3_file();
        if let Kind::Rar3File { known_start, .. } = &mut kind {
            *known_start = start;
        }
        let tiny = Mask { charset: b"abcd".to_vec(), min: 4, max: 4 };
        let out = crate::cpu::run_mask(&kind, &tiny, 4, &ctl, None);
        assert_eq!(matches!(out, Outcome::Found(_)), found);
    }
}

#[test]
#[ignore]
fn known_start_on_gpu() {
    for api in gpu_apis() {
        let ctl = Control::default();
        let run = |kind: &Kind| crate::gpu::run_mask(kind, &small_mask(), api, &ctl, None).expect("GPU");
        assert_found(run(&with_known_start(&synthetic_start())), &ctl);
        assert!(matches!(run(&with_known_start(b"%PDF-")), Outcome::Exhausted));
        assert_eq!(ctl.possible.take().1, 0, "a wrong header must reject the password");
    }
}

/// Found outright, or (for a CRC-only match) among the possible passwords.
fn assert_found(out: Outcome, ctl: &Control) {
    match out {
        Outcome::Found(pw) => assert_eq!(pw.as_bytes(), PASSWORD),
        Outcome::Exhausted => {
            let (possible, _) = ctl.possible.take();
            assert!(possible.iter().any(|p| p.as_bytes() == PASSWORD), "password not among {possible:?}");
        }
        Outcome::Stopped(_) => panic!("stopped"),
    }
}

fn every_format() -> Vec<(&'static str, Kind)> {
    vec![
        ("rar5", targets::rar5()),
        ("rar3-hp", targets::rar3_hp()),
        ("rar3-file", targets::rar3_file()),
        ("rar3-lz", targets::rar4_archive(crate::archive::rar4_tests::How::Lz)),
        ("rar3-ppm", targets::rar4_archive(crate::archive::rar4_tests::How::Ppm)),
        ("rar15-stored", targets::rar4_archive(crate::archive::rar4_tests::How::Old(crate::archive::OldCipher::Rar15))),
        ("rar20-stored", targets::rar4_archive(crate::archive::rar4_tests::How::Old(crate::archive::OldCipher::Rar20))),
        ("zip-aes128", targets::zip_aes(16)),
        ("zip-aes192", targets::zip_aes(24)),
        ("zip-aes256", targets::zip_aes(32)),
        ("zipcrypto-store", targets::zip_crypto(false)),
        ("zipcrypto-store64k", targets::zip_crypto_sized(false, 64 * 1024)),
        ("zipcrypto-defl", targets::zip_crypto(true)),
        ("7z", targets::sevenzip(10)),
        ("pdf-r2", crate::pdf::target(2, false, PASSWORD)),
        ("pdf-r3", crate::pdf::target(3, false, PASSWORD)),
        ("pdf-r4", crate::pdf::target(4, false, PASSWORD)),
        ("pdf-r4-owner", crate::pdf::target(4, true, PASSWORD)),
        ("pdf-r3-probe", crate::pdf::probe_target(3, false, PASSWORD)),
        ("pdf-r4-aes-probe", crate::pdf::probe_target(4, true, PASSWORD)),
        ("pdf-r5", crate::pdf::target(5, false, PASSWORD)),
        ("pdf-r5-owner", crate::pdf::target(5, true, PASSWORD)),
        ("pdf-r6", crate::pdf::target(6, false, PASSWORD)),
        ("pdf-r6-owner", crate::pdf::target(6, true, PASSWORD)),
        ("pdf-r7", crate::pdf::target(7, false, PASSWORD)),
        ("pdf-r7-owner", crate::pdf::target(7, true, PASSWORD)),
    ]
}

/// The 40-bit PDF key search, with a key whose bytes come from "abcd".
fn pdf_key_targets() -> Vec<(&'static str, Kind)> {
    vec![("pdf-key-r2", crate::pdf::key_target(2, b"dcbad")), ("pdf-key-r3", crate::pdf::key_target(3, b"dcbad"))]
}

fn key_mask() -> Mask {
    Mask { charset: b"abcd".to_vec(), min: 5, max: 5 }
}

fn assert_key(out: Outcome, name: &str) {
    match out {
        Outcome::Found(key) => assert_eq!(key, crate::archive::hex(b"dcbad"), "{name}"),
        _ => panic!("{name}: key not found"),
    }
}

#[test]
fn cpu_finds_pdf_keys() {
    for (name, kind) in pdf_key_targets() {
        assert_key(crate::cpu::run_mask(&kind, &key_mask(), 4, &Control::default(), None), name);
    }
}

#[test]
#[ignore]
fn gpu_finds_pdf_keys() {
    for api in gpu_apis() {
        for (name, kind) in pdf_key_targets() {
            let out = crate::gpu::run_mask(&kind, &key_mask(), api, &Control::default(), None).unwrap_or_else(|e| panic!("{api:?} {name}: {e}"));
            assert_key(out, name);
        }
    }
}

#[test]
fn cpu_finds_every_format() {
    for (name, kind) in every_format() {
        let ctl = Control::default();
        assert!(crate::check::check(&kind, PASSWORD), "{name}");
        assert_found(crate::cpu::run_mask(&kind, &small_mask(), 4, &ctl, None), &ctl);
    }
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

/// hashcat's own example hashes (`hashcat --example-hashes -m <mode>`), password "hashcat".
#[test]
fn hashcat_example_hashes_verify() {
    let rar3_file = Kind::Rar3File {
        salt: unhex("e54a73729887cb53").try_into().unwrap(),
        data: unhex("34620bcca8176642a210b1051901921e"),
        // written in the hash as its little-endian bytes
        crc: u32::from_le_bytes(unhex("49b0a846").try_into().unwrap()),
        unp_size: 14,
        known_start: vec![],
        file: Default::default(),
    };
    let rar5 = Kind::Rar5 {
        salt: unhex("38466361001011015181344360681307").try_into().unwrap(),
        kdf: 15,
        check: unhex("cc7a30583e62676a").try_into().unwrap(),
    };
    let rar3_hp = Kind::Rar3Hp {
        salt: unhex("45109af8ab5f297a").try_into().unwrap(),
        enc: unhex("adbf6c5385d7a40373e8f77d7b89d317").try_into().unwrap(),
    };
    let zip_aes = Kind::ZipAes {
        salt: unhex("0675369741458183"),
        klen: 16,
        verifier: unhex("5dc5").try_into().unwrap(),
        enc: vec![],
        auth: unhex("36b85538918416712640").try_into().unwrap(),
    };
    // $7z$0$14$0$$11$33363437353138333138300000000000$2365089182$16$12$d00321533b483f54a523f624a5f63269
    let iv = unhex("33363437353138333138300000000000").try_into().unwrap();
    let sevenzip = Kind::SevenZip(Box::new(crate::sevenzip::SevenZip::stored(14, vec![], iv, unhex("d00321533b483f54a523f624a5f63269"), 12, 2365089182)));
    for kind in [rar3_file, rar5, rar3_hp, zip_aes, sevenzip] {
        assert!(crate::check::check(&kind, b"hashcat"));
        assert!(!crate::check::check(&kind, b"hashcaT"));
    }
}

#[test]
fn cpu_finds_with_dictionary() {
    let dict = crate::candidates::Dict { words: vec![b"x".to_vec(), b"abcd".to_vec()], rules: crate::candidates::default_rules() };
    let ctl = Control::default();
    assert_found(crate::cpu::run_dict(&targets::zip_aes(32), &dict, 4, &ctl, None), &ctl);
}

/// The GPU APIs this computer offers; each GPU test runs on all of them.
fn gpu_apis() -> Vec<crate::gpu::Api> {
    let all = [crate::gpu::Api::Cuda, crate::gpu::Api::Opencl, crate::gpu::Api::Auto];
    let apis: Vec<_> = all.into_iter().filter(|&api| crate::gpu::available(api)).collect();
    assert!(!apis.is_empty(), "no GPU API available");
    println!("GPU APIs tested: {apis:?}");
    apis
}

#[test]
#[ignore]
fn gpu_finds() {
    for api in gpu_apis() {
        for (name, kind) in every_format() {
            if crate::gpu::unsupported_reason(&kind, &small_mask()).is_none() {
                let ctl = Control::default();
                let out = crate::gpu::run_mask(&kind, &small_mask(), api, &ctl, None).unwrap_or_else(|e| panic!("{api:?} {name}: {e}"));
                assert_found(out, &ctl);
            }
        }
    }
}

#[test]
#[ignore]
fn gpu_falls_back_to_opencl() {
    let ctl = Control::default();
    assert_found(crate::gpu::tests::run_with_broken_cuda(&targets::zip_aes(16), &small_mask(), &ctl).expect("GPU"), &ctl);
}

#[test]
#[ignore]
fn gpu_finds_on_two_devices() {
    for api in gpu_apis() {
        for kind in [targets::rar5(), targets::rar3_hp(), targets::zip_crypto(true)] {
            let ctl = Control::default();
            assert_found(crate::gpu::tests::run_on_two_contexts(&kind, &small_mask(), api, &ctl).expect("GPU"), &ctl);
        }
    }
}

/// A length with more than 2^64 candidates (95^12): resumed just before a
/// password whose index crosses into a new piece of the kernels' index.
#[test]
#[ignore]
fn gpu_finds_beyond_u64() {
    let password = b"~}         x";
    let mask = Mask { charset: (b' '..=b'~').collect(), min: 12, max: 12 };
    let idx = password.iter().fold(0u128, |i, &c| i * 95 + (c - b' ') as u128);
    let kind = targets::zip_crypto_for(password, true, 300_000);
    for api in gpu_apis() {
        let ctl = Control::default();
        let resume = crate::state::Resume { len: 12, idx: idx - 3_000_000_000 };
        match crate::gpu::run_mask(&kind, &mask, api, &ctl, Some(resume)).expect("GPU") {
            Outcome::Found(pw) => assert_eq!(pw.as_bytes(), password, "{api:?}"),
            _ => panic!("{api:?}: not found"),
        }
    }
}

/// The GPU deflate filter on each deflate block type: stored (incompressible
/// data), fixed Huffman (a few bytes) and dynamic Huffman (a large file).
#[test]
#[ignore]
fn gpu_finds_every_deflate_block_type() {
    let noise: Vec<u8> = (0..300u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let few = b"abcabcabc".to_vec();
    let many: Vec<u8> = (0..300_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 & 0x3f).collect();
    for (plain, block_type) in [(noise, 0), (few, 1), (many, 2)] {
        assert_eq!((targets::deflated(&plain)[0] >> 1) & 3, block_type);
        let kind = targets::zip_crypto_of(PASSWORD, true, &plain);
        for api in gpu_apis() {
            let ctl = Control::default();
            assert_found(crate::gpu::run_mask(&kind, &small_mask(), api, &ctl, None).expect("GPU"), &ctl);
        }
    }
}

// ------------------------------------------------------------------ benchmarks

/// Single-thread KDF cost: the generic crates vs the compress-based versions.
#[test]
#[ignore]
fn bench_kdf() {
    fn time(name: &str, n: u32, mut f: impl FnMut(u32)) {
        let t = Instant::now();
        for i in 0..n {
            f(i);
        }
        println!("{name:<28} {:>8.0} /s", n as f64 / t.elapsed().as_secs_f64());
    }
    let salt = [7u8; 16];
    time("pbkdf2 crate sha256 x32800", 200, |i| {
        let mut dk = [0u8; 32];
        pbkdf2::pbkdf2_hmac::<sha2::Sha256>(&i.to_le_bytes(), &salt, 32800, &mut dk);
    });
    time("kdf.rs sha256 x32800", 200, |i| {
        crate::kdf::SHA256.pbkdf2_block(&i.to_le_bytes(), &salt, 32800, 1);
    });
    time("rar3 reference", 200, |i| {
        crate::kdf::tests::rar3_kdf_reference(&i.to_le_bytes(), &[1; 8]);
    });
    time("rar3 kdf.rs", 200, |i| {
        crate::kdf::rar3_kdf(&i.to_le_bytes(), &[1; 8]);
    });
}
