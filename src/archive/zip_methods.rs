// Author: Lechnio (https://github.com/Lechnio)
//! The compression methods a ZipCrypto test file is verified through: the
//! known bits at the start of each method's stream reject most wrong
//! passwords cheaply (on the GPU too), and the rest are unpacked in full and
//! checked against the file's size and CRC-32, which proves the password.

use super::deflate64;
use std::io::{self, BufRead, Read, Write};

pub const STORED: u16 = 0;
pub const DEFLATED: u16 = 8;
pub const DEFLATE64: u16 = 9;
pub const BZIP2: u16 = 12;
pub const LZMA: u16 = 14;
pub const ZSTD: u16 = 93;
pub const XZ: u16 = 95;
pub const PPMD: u16 = 98;

/// A method's name for the analysis report.
pub fn name(method: u16) -> Option<&'static str> {
    Some(match method {
        STORED => "no compression",
        1 => "Shrink",
        2..=5 => "Reduce",
        6 => "Implode",
        DEFLATED => "deflate",
        DEFLATE64 => "Deflate64",
        BZIP2 => "BZip2",
        LZMA => "LZMA",
        ZSTD => "Zstandard",
        XZ => "XZ",
        PPMD => "PPMd var.I rev.1",
        _ => return None,
    })
}

/// Can a file of this method be unpacked (and so verified exactly)?
pub fn can_unpack(method: u16) -> bool {
    matches!(method, STORED | DEFLATED | DEFLATE64 | BZIP2 | LZMA | ZSTD | XZ | PPMD) || super::zip_legacy::supports(method)
}

/// How the GPU filters candidates for a test file of this method.
pub enum GpuFilter {
    Stored,
    Deflate { deflate64: bool },
    /// Known bits at the stream's start; `strong` = enough of them that a
    /// single file's hits are few enough for the CPU to unpack.
    Probe { strong: bool },
    None,
}

pub fn gpu_filter(method: u16) -> GpuFilter {
    match method {
        STORED => GpuFilter::Stored,
        DEFLATED => GpuFilter::Deflate { deflate64: false },
        DEFLATE64 => GpuFilter::Deflate { deflate64: true },
        BZIP2 | LZMA | ZSTD | XZ => GpuFilter::Probe { strong: true },
        m if can_unpack(m) => GpuFilter::Probe { strong: false },
        _ => GpuFilter::None,
    }
}

/// Lower is better: how well a test file of this method proves a password.
/// Deflate is filtered by its block structure and unpacked fast; the methods
/// with a known stream header (BZip2, LZMA, XZ, Zstandard) and Deflate64
/// next; a stored file only has its CRC; PPMd and the legacy methods have
/// next to no header, so many wrong passwords must be unpacked in full.
pub fn rank(method: u16) -> u8 {
    match method {
        DEFLATED => 0,
        DEFLATE64 | BZIP2 | LZMA | ZSTD | XZ => 1,
        STORED => 2,
        m if can_unpack(m) => 3,
        _ => 4,
    }
}

/// The known bits at the start of a method's stream: (value, mask) per byte.
pub fn probe(method: u16, unp: u64) -> Vec<(u8, u8)> {
    let exact = |b: &[u8]| b.iter().map(|&b| (b, 0xff)).collect::<Vec<_>>();
    match method {
        BZIP2 => {
            // "BZh" + level '1'-'9', then the first block's magic (pi) or, for
            // no data, the end-of-stream magic (sqrt(pi))
            let mut p = exact(b"BZh");
            p.push((0x30, 0xf0));
            p.extend(exact(if unp == 0 { &[0x17, 0x72, 0x45, 0x38, 0x50, 0x90] } else { &[0x31, 0x41, 0x59, 0x26, 0x53, 0x59] }));
            p
        }
        // version (2 B), properties size = 5 (2 B), properties (5 B), and the
        // range coder's first byte, always 0
        LZMA => vec![(0, 0), (0, 0), (5, 0xff), (0, 0xff), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0xff)],
        // magic, stream flags 00 0x (x = check type 0-15, all defined ones < 16)
        XZ => {
            let mut p = exact(&[0xfd, b'7', b'z', b'X', b'Z', 0]);
            p.extend([(0, 0xff), (0, 0xf0)]);
            p
        }
        // frame magic, then the frame header descriptor's reserved bit
        ZSTD => {
            let mut p = exact(&[0x28, 0xb5, 0x2f, 0xfd]);
            p.push((0, 0x08));
            p
        }
        // order-1 (4 bits), memory in MB - 1 (8 bits), restore method 0-2 (4 bits)
        PPMD => vec![(0, 0), (0, 0xc0)],
        // Shrink's first 9-bit code is a byte
        1 if unp > 0 => vec![(0, 0), (0, 0x01)],
        _ => vec![],
    }
}

/// Does the probe match the decrypted start of the stream.
pub fn probe_matches(probe: &[(u8, u8)], start: &[u8]) -> bool {
    start.len() >= probe.len() && probe.iter().zip(start).all(|(&(v, m), &b)| b & m == v)
}

/// CRC-32 and count of what is written, refusing anything past `limit`
/// (which stops a decoder that runs on).
struct CrcSink {
    hasher: crc32fast::Hasher,
    written: u64,
    limit: u64,
}

impl Write for CrcSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() as u64 > self.limit - self.written {
            return Err(io::Error::other("more data than the file's size"));
        }
        self.hasher.update(buf);
        self.written += buf.len() as u64;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Does `input` (a file's decrypted data) unpack to exactly `unp` bytes with
/// this CRC-32; `flags` = the file's general purpose flags (Implode's options).
pub fn unpacks_to(method: u16, flags: u16, mut input: impl BufRead, unp: u64, crc: u32) -> bool {
    let mut sink = CrcSink { hasher: crc32fast::Hasher::new(), written: 0, limit: unp };
    let ok = match method {
        STORED => io::copy(&mut input, &mut sink).is_ok(),
        DEFLATED | DEFLATE64 => deflate64::inflate(input, &mut sink, method == DEFLATE64).is_ok(),
        BZIP2 => io::copy(&mut bzip2::bufread::BzDecoder::new(input), &mut sink).is_ok(),
        LZMA => lzma(input, &mut sink, unp).is_ok(),
        XZ => lzma_rs::xz_decompress(&mut input, &mut sink).is_ok(),
        ZSTD => zstd(input, &mut sink).is_ok(),
        PPMD => ppmd(input, &mut sink, unp).is_ok(),
        m => super::zip_legacy::unpack(m, flags, input, &mut sink, unp).is_ok(),
    };
    ok && sink.written == unp && sink.hasher.finalize() == crc
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// ZIP's LZMA: the LZMA SDK version (2 B), the size of the properties (2 B,
/// = 5), the properties, then the raw stream (with or without an end marker).
fn lzma(mut input: impl BufRead, out: &mut impl Write, unp: u64) -> io::Result<()> {
    let mut header = [0u8; 4];
    input.read_exact(&mut header)?;
    if u16::from_le_bytes([header[2], header[3]]) != 5 {
        return Err(bad("unexpected LZMA properties size"));
    }
    let options = lzma_rs::decompress::Options {
        unpacked_size: lzma_rs::decompress::UnpackedSize::UseProvided(Some(unp)),
        memlimit: None,
        allow_incomplete: false,
    };
    lzma_rs::lzma_decompress_with_options(&mut input, out, &options).map_err(|e| bad(&e.to_string()))
}

fn zstd(input: impl BufRead, out: &mut impl Write) -> io::Result<()> {
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(input).map_err(|e| bad(&e.to_string()))?;
    io::copy(&mut decoder, out).map(|_| ())
}

/// ZIP's PPMd (variant I, revision 1): a 16-bit header with the model order,
/// its memory and the restore method, then the PPMd8 stream.
fn ppmd(mut input: impl BufRead, out: &mut impl Write, unp: u64) -> io::Result<()> {
    let mut header = [0u8; 2];
    input.read_exact(&mut header)?;
    let v = u16::from_le_bytes(header) as u32;
    let (order, mem, restore) = ((v & 0xf) + 1, ((v >> 4) & 0xff) + 1, v >> 12);
    if order < 2 || restore > 1 {
        return Err(bad("unsupported PPMd parameters"));
    }
    let decoder = ppmd_rust::Ppmd8Decoder::new(input, order, mem << 20, restore.into()).map_err(|e| bad(&format!("{e:?}")))?;
    io::copy(&mut decoder.take(unp), out).map(|_| ())
}
