// Author: Lechnio (https://github.com/Lechnio)
//! Inflate for Deflate64 (ZIP method 9, PKWARE's "enhanced deflate"): deflate
//! with a 64 KB window, length code 285 = 3 + 16 extra bits and the distance
//! codes 30 and 31. With `deflate64` false it is plain deflate (RFC 1951);
//! flate2 does that one faster, so it serves the tests only.

use std::io::{self, BufRead, Write};

const WINDOW: usize = 1 << 16;
const MASK: u64 = WINDOW as u64 - 1;
const MAX_BITS: usize = 15;

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u32; 32] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385,
    24577, 32769, 49153,
];
const DEXT: [u8; 32] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14];
/// The order the code-length code's lengths are stored in.
const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

/// A canonical Huffman code: codes per length and the symbols in code order.
struct Huffman {
    count: [u16; MAX_BITS + 1],
    symbol: Vec<u16>,
}

impl Huffman {
    /// The code and how many codes short of complete it is (0 = complete);
    /// an over-subscribed set of lengths is no code at all.
    fn new(lengths: &[u8]) -> io::Result<(Self, i32)> {
        let mut count = [0u16; MAX_BITS + 1];
        lengths.iter().for_each(|&l| count[l as usize] += 1);
        count[0] = 0;
        let mut left = 1i32;
        for &c in &count[1..] {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err(bad("over-subscribed Huffman code"));
            }
        }
        let mut offs = [0u16; MAX_BITS + 2];
        for len in 1..=MAX_BITS {
            offs[len + 1] = offs[len] + count[len];
        }
        let mut symbol = vec![0u16; offs[MAX_BITS + 1] as usize];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Ok((Huffman { count, symbol }, left))
    }

    /// A literal/length or distance code: incomplete only if it has a single code.
    fn new_data(lengths: &[u8]) -> io::Result<Self> {
        let (h, left) = Self::new(lengths)?;
        if left > 0 && h.symbol.len() != 1 {
            return Err(bad("incomplete Huffman code"));
        }
        Ok(h)
    }
}

struct Inflater<R, W> {
    input: R,
    bitbuf: u64,
    bitcnt: u32,
    window: Vec<u8>,
    /// Bytes produced so far and how many of them went to `out`.
    pos: u64,
    flushed: u64,
    out: W,
    deflate64: bool,
}

impl<R: BufRead, W: Write> Inflater<R, W> {
    fn bits(&mut self, n: u32) -> io::Result<u32> {
        while self.bitcnt < n {
            let byte = match self.input.fill_buf()?.first() {
                Some(&b) => b,
                None => return Err(io::ErrorKind::UnexpectedEof.into()),
            };
            self.input.consume(1);
            self.bitbuf |= (byte as u64) << self.bitcnt;
            self.bitcnt += 8;
        }
        let v = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(v)
    }

    fn decode(&mut self, h: &Huffman) -> io::Result<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for &count in &h.count[1..] {
            code |= self.bits(1)? as i32;
            let count = count as i32;
            if code - count < first {
                return Ok(h.symbol[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(bad("invalid Huffman code"))
    }

    fn put(&mut self, b: u8) -> io::Result<()> {
        self.window[(self.pos & MASK) as usize] = b;
        self.pos += 1;
        if self.pos - self.flushed == WINDOW as u64 {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        let n = (self.pos - self.flushed) as usize;
        let start = (self.flushed & MASK) as usize;
        self.out.write_all(&self.window[start..start + n])?;
        self.flushed = self.pos;
        Ok(())
    }

    fn stored(&mut self) -> io::Result<()> {
        self.bits(self.bitcnt % 8)?;
        let len = self.bits(16)?;
        if len != !self.bits(16)? & 0xffff {
            return Err(bad("stored block length does not match its complement"));
        }
        for _ in 0..len {
            let b = self.bits(8)? as u8;
            self.put(b)?;
        }
        Ok(())
    }

    fn codes(&mut self, lit: &Huffman, dist: &Huffman) -> io::Result<()> {
        loop {
            let sym = self.decode(lit)? as usize;
            if sym < 256 {
                self.put(sym as u8)?;
                continue;
            }
            if sym == 256 {
                return Ok(());
            }
            let i = sym - 257;
            if i >= LBASE.len() {
                return Err(bad("invalid length code"));
            }
            let (base, ext) = if i == 28 && self.deflate64 { (3, 16) } else { (LBASE[i] as u32, LEXT[i] as u32) };
            let len = base + self.bits(ext)?;
            let d = self.decode(dist)? as usize;
            if d >= if self.deflate64 { 32 } else { 30 } {
                return Err(bad("invalid distance code"));
            }
            let distance = (DBASE[d] + self.bits(DEXT[d] as u32)?) as u64;
            if distance > self.pos {
                return Err(bad("distance before the start of the data"));
            }
            for _ in 0..len {
                let b = self.window[((self.pos - distance) & MASK) as usize];
                self.put(b)?;
            }
        }
    }

    fn dynamic(&mut self) -> io::Result<(Huffman, Huffman)> {
        let nlen = self.bits(5)? as usize + 257;
        let ndist = self.bits(5)? as usize + 1;
        let ncode = self.bits(4)? as usize + 4;
        if nlen > 286 || (!self.deflate64 && ndist > 30) {
            return Err(bad("too many length or distance codes"));
        }
        let mut lengths = [0u8; 286 + 32];
        for &o in &ORDER[..ncode] {
            lengths[o] = self.bits(3)? as u8;
        }
        let (lencode, left) = Huffman::new(&lengths[..19])?;
        if left != 0 {
            return Err(bad("incomplete code-length code"));
        }
        let mut index = 0;
        while index < nlen + ndist {
            let sym = self.decode(&lencode)?;
            if sym < 16 {
                lengths[index] = sym as u8;
                index += 1;
                continue;
            }
            let (value, repeat) = match sym {
                16 if index == 0 => return Err(bad("repeat with no previous length")),
                16 => (lengths[index - 1], 3 + self.bits(2)?),
                17 => (0, 3 + self.bits(3)?),
                _ => (0, 11 + self.bits(7)?),
            };
            let end = index + repeat as usize;
            if end > nlen + ndist {
                return Err(bad("too many code lengths"));
            }
            lengths[index..end].fill(value);
            index = end;
        }
        if lengths[256] == 0 {
            return Err(bad("no end-of-block code"));
        }
        Ok((Huffman::new_data(&lengths[..nlen])?, Huffman::new_data(&lengths[nlen..nlen + ndist])?))
    }
}

/// Inflates `input` into `out`, up to the end of the last block.
pub fn inflate(input: impl BufRead, out: impl Write, deflate64: bool) -> io::Result<()> {
    let mut s = Inflater { input, bitbuf: 0, bitcnt: 0, window: vec![0; WINDOW], pos: 0, flushed: 0, out, deflate64 };
    let fixed = fixed_codes();
    loop {
        let last = s.bits(1)? == 1;
        match s.bits(2)? {
            0 => s.stored()?,
            1 => s.codes(&fixed.0, &fixed.1)?,
            2 => {
                let (lit, dist) = s.dynamic()?;
                s.codes(&lit, &dist)?;
            }
            _ => return Err(bad("invalid block type")),
        }
        if last {
            return s.flush();
        }
    }
}

fn fixed_codes() -> (Huffman, Huffman) {
    let mut lengths = [8u8; 288];
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    // all 32 distance codes (30 and 31 are invalid in plain deflate, checked when used)
    let lit = Huffman::new(&lengths).expect("fixed code").0;
    let dist = Huffman::new(&[5u8; 32]).expect("fixed code").0;
    (lit, dist)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<u8> {
        let mut x = 12345u32;
        (0..n)
            .map(|i| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                if i % 7 < 3 { b"the quick brown fox "[i % 20] } else { (x >> 24) as u8 & 0x1f }
            })
            .collect()
    }

    #[test]
    fn inflates_what_flate2_deflates() {
        use std::io::Write as _;
        for level in [0, 1, 6, 9] {
            let plain = sample(200_000);
            let mut e = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::new(level));
            e.write_all(&plain).unwrap();
            let packed = e.finish().unwrap();
            let mut out = vec![];
            inflate(&packed[..], &mut out, false).unwrap();
            assert!(out == plain, "level {level}");
        }
    }

    #[test]
    fn inflates_deflate64_specifics() {
        let plain = super::super::zip_tests::deflate64_sample();
        let packed = super::super::zip_tests::deflate64(&plain);
        let mut out = vec![];
        inflate(&packed[..], &mut out, true).unwrap();
        assert!(out == plain);
        // the same stream read as plain deflate is something else
        let mut out = vec![];
        assert!(inflate(&packed[..], &mut out, false).is_err() || out != plain);
    }
}
