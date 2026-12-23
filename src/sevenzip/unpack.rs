// Author: Lechnio (https://github.com/Lechnio)
//! Checking a 7z key: decrypting the folder's streams on demand and decoding
//! them through the codec, BCJ2 and the filters into a CRC-32, stopping as
//! soon as the CRC is decided.

use super::bcj2;
use super::filters::Converter;
use super::{SevenZip, decode};
use aes::cipher::{BlockDecrypt, KeyInit};
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::sync::Arc;

/// Plaintext handed to the codec at first; grows 4x per read up to `MAX_CHUNK`,
/// so a wrong key usually fails after very little decryption.
const FIRST_CHUNK: usize = 64;
const MAX_CHUNK: usize = 4096;
/// Reads from the archive file (the part of a large stream kept out of memory).
const FILE_CHUNK: usize = 64 << 10;

/// One packed stream of a folder and how it decodes.
pub struct Stream {
    /// The AES-256-CBC IV, if the stream is encrypted.
    pub iv: Option<[u8; 16]>,
    /// The packed bytes, or their first part when `tail` holds the rest.
    pub data: Vec<u8>,
    pub tail: Option<Tail>,
    /// Bytes the AES layer decrypts to; the rest of the last block is padding.
    pub aes_out: u64,
    pub codec: super::Codec,
    /// Size of the codec's output.
    pub decoded: u64,
}

/// The end of a large packed stream, read from the archive when needed.
pub struct Tail {
    pub file: Arc<File>,
    pub offset: u64,
    pub len: u64,
    /// The stream's last two AES blocks, for the padding check.
    pub end: [u8; 32],
}

impl Stream {
    pub fn len(&self) -> u64 {
        self.data.len() as u64 + self.tail.as_ref().map_or(0, |t| t.len)
    }

    fn reader<'a>(&'a self, cipher: &'a aes::Aes256) -> PackReader<'a> {
        PackReader { s: self, cipher: self.iv.map(|_| cipher), prev: self.iv.unwrap_or_default(), at: 0, left: self.aes_out, buf: vec![], pos: 0, chunk: FIRST_CHUNK }
    }

    /// The whole decoded stream (BCJ2's side streams).
    fn decode_all(&self, cipher: &aes::Aes256) -> io::Result<Vec<u8>> {
        let mut out = vec![];
        decode(self.codec, &mut self.reader(cipher), self.decoded, &mut out)?;
        Ok(out)
    }

    /// The rest of the last AES block is padding: zeros from 7-Zip itself,
    /// PKCS#7-style from some other writers (hashcat's example). A cheap test of
    /// the last block alone; anything else cannot be the right key.
    fn padding_is_valid(&self, cipher: &aes::Aes256) -> bool {
        let Some(iv) = self.iv else { return true };
        let n = self.len();
        let pad = n.saturating_sub(self.aes_out) as usize;
        if pad == 0 || pad >= 16 || n < 16 {
            return true;
        }
        let (prev, last): (&[u8], &[u8]) = match &self.tail {
            Some(t) => (&t.end[..16], &t.end[16..]),
            None => {
                let d = &self.data;
                let n = d.len();
                (if n >= 32 { &d[n - 32..n - 16] } else { &iv[..] }, &d[n - 16..])
            }
        };
        let mut block = *aes::Block::from_slice(last);
        cipher.decrypt_block(&mut block);
        let mut padding = block.iter().zip(prev).skip(16 - pad).map(|(b, p)| b ^ p);
        let first = padding.next().unwrap_or(0);
        (first == 0 || first as usize == pad) && padding.all(|b| b == first)
    }
}

/// A packed stream, AES-256-CBC-decrypted on demand, in chunks that start small and grow.
struct PackReader<'a> {
    s: &'a Stream,
    cipher: Option<&'a aes::Aes256>,
    prev: [u8; 16],
    /// Packed bytes consumed.
    at: u64,
    /// Plaintext bytes still to deliver (the padding is never delivered).
    left: u64,
    buf: Vec<u8>,
    pos: usize,
    chunk: usize,
}

impl PackReader<'_> {
    fn refill(&mut self) -> io::Result<()> {
        let mem = self.s.data.len() as u64;
        let mut take = (self.chunk as u64).min(self.s.len() - self.at);
        if self.at < mem {
            take = take.min(mem - self.at);
        }
        if self.cipher.is_some() {
            take = take / 16 * 16;
        }
        self.buf.resize(take as usize, 0);
        if self.at < mem {
            self.buf.copy_from_slice(&self.s.data[self.at as usize..(self.at + take) as usize]);
        } else if let Some(t) = &self.s.tail {
            read_exact_at(&t.file, &mut self.buf, t.offset + (self.at - mem))?;
        }
        if let Some(cipher) = self.cipher {
            for c in self.buf.as_chunks_mut::<16>().0 {
                let ct = *c;
                let block = aes::Block::from_mut_slice(c);
                cipher.decrypt_block(block);
                block.iter_mut().zip(self.prev).for_each(|(b, p)| *b ^= p);
                self.prev = ct;
            }
        }
        self.at += take;
        self.buf.truncate(self.left.min(take) as usize);
        self.left -= self.buf.len() as u64;
        self.pos = 0;
        let max = if self.at < mem { MAX_CHUNK } else { FILE_CHUNK };
        self.chunk = (self.chunk * 4).min(max);
        Ok(())
    }
}

impl Read for PackReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let available = self.fill_buf()?;
        let n = available.len().min(out.len());
        out[..n].copy_from_slice(&available[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for PackReader<'_> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos == self.buf.len() && self.left > 0 {
            self.refill()?;
        }
        Ok(&self.buf[self.pos..])
    }
    fn consume(&mut self, n: usize) {
        self.pos += n;
    }
}

fn read_exact_at(f: &File, mut buf: &mut [u8], mut off: u64) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(f, buf, off)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(f, buf, off)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        off += n as u64;
    }
    Ok(())
}

// ------------------------------------------------------------------ the writer chain

/// A step after the codec: takes its output, passes its own on, and is told when the input ends.
trait Sink: Write {
    fn finish(&mut self) -> io::Result<()>;
}

struct End<'a, W: Write>(&'a mut W);

impl<W: Write> Write for End<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl<W: Write> Sink for End<'_, W> {
    fn finish(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A filter; it holds back the few bytes that may start an instruction until more arrive.
struct FilterSink<'a> {
    conv: Converter,
    pending: Vec<u8>,
    next: Box<dyn Sink + 'a>,
}

impl Write for FilterSink<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.pending.extend_from_slice(buf);
        let n = self.conv.convert(&mut self.pending);
        self.next.write_all(&self.pending[..n])?;
        self.pending.drain(..n);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Sink for FilterSink<'_> {
    fn finish(&mut self) -> io::Result<()> {
        self.next.write_all(&std::mem::take(&mut self.pending))?;
        self.next.finish()
    }
}

/// BCJ2's call, jump and range-coder streams, each decoded whole when first needed.
struct Sides<'a> {
    streams: &'a [Stream; 3],
    cipher: &'a aes::Aes256,
    data: [Option<Vec<u8>>; 3],
    at: [usize; 3],
}

impl bcj2::Sides for Sides<'_> {
    fn get(&mut self, i: usize, n: usize) -> io::Result<&[u8]> {
        if self.data[i].is_none() {
            self.data[i] = Some(self.streams[i].decode_all(self.cipher)?);
        }
        let data = self.data[i].as_deref().unwrap();
        let got = data.get(self.at[i]..self.at[i] + n).ok_or_else(|| io::Error::other("BCJ2 stream ends early"))?;
        self.at[i] += n;
        Ok(got)
    }
}

struct Bcj2Sink<'a> {
    dec: bcj2::Decoder<Sides<'a>>,
    out: Vec<u8>,
    next: Box<dyn Sink + 'a>,
}

impl Write for Bcj2Sink<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.out.clear();
        self.dec.decode(buf, &mut self.out)?;
        self.next.write_all(&self.out)?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Sink for Bcj2Sink<'_> {
    fn finish(&mut self) -> io::Result<()> {
        self.next.finish()
    }
}

/// Decodes the folder into `out`: the main stream through the codec, then BCJ2 and the filters.
fn unpack(sz: &SevenZip, cipher: &aes::Aes256, out: &mut impl Write) -> io::Result<()> {
    let mut sink: Box<dyn Sink + '_> = Box::new(End(out));
    for &f in sz.filters.iter().rev() {
        sink = Box::new(FilterSink { conv: Converter::decoder(f), pending: vec![], next: sink });
    }
    if let Some(b) = &sz.bcj2 {
        let sides = Sides { streams: &b.sides, cipher, data: [None, None, None], at: [0; 3] };
        sink = Box::new(Bcj2Sink { dec: bcj2::Decoder::new(sides, b.size), out: vec![], next: sink });
    }
    decode(sz.main.codec, &mut sz.main.reader(cipher), sz.main.decoded, &mut sink)?;
    sink.finish()
}

/// The streams BCJ2 reads besides the main one.
pub struct Bcj2 {
    /// CALL addresses, jump addresses, range coder.
    pub sides: [Stream; 3],
    /// BCJ2's output size.
    pub size: u64,
}

/// The part of a 7z check that follows the (expensive) key derivation.
pub fn key_matches(sz: &SevenZip, key: &[u8; 32]) -> bool {
    let cipher = aes::Aes256::new(&(*key).into());
    let sides = sz.bcj2.iter().flat_map(|b| b.sides.iter());
    if !std::iter::once(&sz.main).chain(sides).all(|s| s.padding_is_valid(&cipher)) {
        return false;
    }
    let mut sink = CrcSink { hasher: crc32fast::Hasher::new(), written: 0, limit: sz.crc_len };
    let unpacked = unpack(sz, &cipher, &mut sink);
    match sz.crc {
        Some(crc) => sink.written == sz.crc_len && sink.hasher.finalize() == crc,
        None => unpacked.is_ok() && sink.written == sz.crc_len,
    }
}

/// CRC-32 of the first `limit` bytes written; refuses more, which stops the decoder early.
struct CrcSink {
    hasher: crc32fast::Hasher,
    written: u64,
    limit: u64,
}

impl Write for CrcSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let take = buf.len().min((self.limit - self.written) as usize);
        if take == 0 && !buf.is_empty() {
            return Err(io::Error::other("enough data for the CRC"));
        }
        self.hasher.update(&buf[..take]);
        self.written += take as u64;
        Ok(take)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
