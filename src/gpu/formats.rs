// Author: Lechnio (https://github.com/Lechnio)
//! Each format's kernel and its arguments (those after the common mask ones),
//! independent of the GPU API that runs it.

use super::limits::ZC_STORED_PREFIXES;
use crate::archive::Kind;
use crate::archive::zip_methods::{GpuFilter, gpu_filter, probe};
use crate::check::CRC_TABLE;
use crate::pdf::GpuJob;

/// The encryption header that precedes every ZipCrypto file's data.
pub(super) const HEADER_LEN: usize = 12;

/// A kernel argument; buffers are uploaded once, before the first launch.
pub(super) enum Arg {
    U32(u32),
    U64(u64),
    Bytes(Vec<u8>),
    Words(Vec<u32>),
}

/// The kernel for a format and its arguments in the order it declares them.
pub(super) struct KernelSpec {
    pub name: &'static str,
    pub args: Vec<Arg>,
    /// Key-derivation kernels hand back a key per candidate, not filter hits.
    pub returns_keys: bool,
    /// Work-items (see Batch) each thread of the kernel takes.
    pub items_per_thread: u64,
}

impl KernelSpec {
    pub fn for_kind(kind: &Kind) -> Self {
        use Arg::*;
        let filter = |name, args| KernelSpec { name, args, returns_keys: false, items_per_thread: 1 };
        let keys = |name, args| KernelSpec { name, args, returns_keys: true, items_per_thread: 1 };
        match kind {
            Kind::RarOld(_) => unreachable!("the old RAR ciphers run on the CPU (gpu::unsupported_reason)"),
            Kind::Rar5 { salt, kdf, check } => {
                let check = be_words(check);
                filter("rar5", vec![U32((1 << kdf) + 32), Words(be_words(salt)), U32(check[0]), U32(check[1])])
            }
            Kind::ZipAes { salt, klen, verifier, .. } => {
                // The verifier follows the two keys: byte 2*klen of the PBKDF2 output,
                // always the start of a word inside a 20-byte SHA-1 block.
                let at = 2 * klen;
                debug_assert!(at % 20 % 4 == 0 && salt.len() % 4 == 0);
                filter(
                    "zipaes",
                    vec![
                        Words(be_words(salt)),
                        U32((salt.len() / 4) as u32),
                        U32((at / 20 + 1) as u32),
                        U32((at % 20 / 4) as u32),
                        U32(u16::from_be_bytes(*verifier) as u32),
                    ],
                )
            }
            Kind::ZipCrypto { files } => {
                let headers: Vec<u8> = files.iter().flat_map(|f| f.data[..HEADER_LEN].iter().copied()).collect();
                let checks: Vec<u8> = files.iter().map(|f| f.check_byte).collect();
                let test = &files[0];
                let body = &test.data[HEADER_LEN..];
                let filter_by = gpu_filter(test.method);
                if let GpuFilter::Probe { .. } = filter_by {
                    // the start of the method's stream; the CPU unpacks the hits
                    let probe: Vec<u8> = probe(test.method, test.unp_size).iter().flat_map(|&(v, m)| [v, m]).collect();
                    let n = probe.len() / 2;
                    return filter(
                        "zipcrypto_probe",
                        vec![
                            Bytes(headers),
                            Bytes(checks),
                            U32(files.len() as u32),
                            Bytes(body[..n.max(1).min(body.len())].to_vec()),
                            Bytes(if probe.is_empty() { vec![0, 0] } else { probe }),
                            U32(n as u32),
                            Words(CRC_TABLE.to_vec()),
                        ],
                    );
                }
                let stored = matches!(filter_by, GpuFilter::Stored);
                let deflate64 = matches!(filter_by, GpuFilter::Deflate { deflate64: true });
                let spec = filter(
                    if stored { "zipcrypto_stored" } else { "zipcrypto_deflate" },
                    vec![
                        Bytes(headers),
                        Bytes(checks),
                        U32(files.len() as u32),
                        Bytes(body.to_vec()),
                        U32(body.len() as u32),
                        U32(test.crc),
                        U64(test.unp_size),
                        Bytes(test.known_start.clone()),
                        U32(test.known_start.len() as u32),
                        U32(deflate64 as u32),
                        Words(CRC_TABLE.to_vec()),
                    ],
                );
                KernelSpec { items_per_thread: if stored { ZC_STORED_PREFIXES } else { 1 }, ..spec }
            }
            Kind::ZipSes(_) => unreachable!("PKWARE Strong Encryption runs on the CPU (see unsupported_reason)"),
            Kind::Rar3Hp { salt, .. } | Kind::Rar3File { salt, .. } => keys("rar3", vec![Bytes(salt.to_vec())]),
            Kind::SevenZip(sz) => keys("sevenzip", vec![Bytes(sz.salt.clone()), U32(sz.salt.len() as u32), U32(sz.cycles as u32)]),
            Kind::Pdf(pdf) | Kind::PdfKey(pdf) => match pdf.gpu_job(matches!(kind, Kind::PdfKey(_))) {
                GpuJob::Rc4 { mode, rev, key_len, rounds, want, msg, msg_blocks, probe, pmsg, pdata } => filter(
                    "pdf_rc4",
                    vec![U32(mode), U32(rev), U32(key_len), U32(rounds), U32(want), Words(msg), U32(msg_blocks), U32(probe), Words(pmsg), Words(pdata)],
                ),
                GpuJob::R5User { s0, s1, want } => filter("pdf_r5", vec![U32(s0), U32(s1), U32(want)]),
                GpuJob::R5Owner { tail, extra_len, want } => {
                    let words = tail.len() as u32;
                    filter("pdf_r5_owner", vec![Words(tail), U32(words), U32(extra_len), U32(want)])
                }
                GpuJob::R6 { salt, udata, ulen, want } => filter("pdf_r6", vec![Bytes(salt), Bytes(udata), U32(ulen), U32(want)]),
            },
        }
    }
}

/// Bytes as big-endian 32-bit words, the way the SHA kernels read them.
fn be_words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| c.iter().enumerate().fold(0, |w, (i, &b)| w | (b as u32) << (24 - 8 * i))).collect()
}
