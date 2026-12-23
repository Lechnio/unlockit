// Author: Lechnio (https://github.com/Lechnio)
//! The legacy ZIP methods of PKZIP 0.9-1.x (APPNOTE section 5.1-5.4):
//! Shrink (1, LZW with partial clearing), Reduce (2-5, follower sets and
//! back-references) and Implode (6, Shannon-Fano coded LZ77). All three are
//! read least significant bit first. They follow Info-ZIP's unshrink.c,
//! unreduce.c and explode.c (Implode's codes are those of canonical Huffman
//! with every bit inverted) and were tested against the encoders in the tests
//! below only: no real archive of these methods was at hand.

use std::io::{self, BufRead, Write};

pub const SHRINK: u16 = 1;
pub const IMPLODE: u16 = 6;
/// General purpose flags of an imploded file: 8 KB window, 3 trees.
pub const IMPLODE_8K: u16 = 0x0002;
pub const IMPLODE_LITERALS: u16 = 0x0004;

pub fn supports(method: u16) -> bool {
    (SHRINK..=IMPLODE).contains(&method)
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

struct Bits<R> {
    input: R,
    buf: u64,
    n: u32,
}

impl<R: BufRead> Bits<R> {
    fn new(input: R) -> Self {
        Bits { input, buf: 0, n: 0 }
    }

    /// `n` bits (at most 32); `None` at the end of the input.
    fn get(&mut self, n: u32) -> io::Result<Option<u32>> {
        while self.n < n {
            let Some(&b) = self.input.fill_buf()?.first() else { return Ok(None) };
            self.input.consume(1);
            self.buf |= (b as u64) << self.n;
            self.n += 8;
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.n -= n;
        Ok(Some(v))
    }

    fn need(&mut self, n: u32) -> io::Result<u32> {
        self.get(n)?.ok_or_else(|| io::ErrorKind::UnexpectedEof.into())
    }
}

/// Unpacks a file of a legacy method; `flags` = its general purpose flags.
pub fn unpack(method: u16, flags: u16, input: impl BufRead, out: &mut impl Write, unp: u64) -> io::Result<()> {
    let mut data = Vec::with_capacity(unp.min(1 << 24) as usize);
    let bits = Bits::new(input);
    match method {
        SHRINK => unshrink(bits, &mut data, unp)?,
        2..=5 => unreduce(bits, &mut data, unp, (method - 1) as u32)?,
        IMPLODE => explode(bits, &mut data, unp, flags)?,
        _ => return Err(bad("unsupported compression method")),
    }
    out.write_all(&data)
}

/// Copies `len` bytes from `dist` back; bytes before the start are zeros.
fn copy_back(out: &mut Vec<u8>, dist: usize, len: usize, unp: u64) {
    for _ in 0..len {
        if out.len() as u64 >= unp {
            return;
        }
        let b = if dist > out.len() { 0 } else { out[out.len() - dist] };
        out.push(b);
    }
}

// ------------------------------------------------------------------ Shrink

const CONTROL: u32 = 256;
const MAX_CODE: usize = 8191;
const FREE: u16 = u16::MAX;

/// A string code: its prefix code (FREE = unused) and where its string was last output.
#[derive(Clone, Copy)]
struct Lzw {
    prefix: u16,
    pos: usize,
    len: usize,
}

/// Every code from 257 up that no other code has as its prefix becomes free;
/// the free codes are handed out lowest first.
fn partial_clear(table: &mut [Lzw], free: &mut std::collections::VecDeque<u16>) {
    let mut is_prefix = vec![false; MAX_CODE + 1];
    for e in &table[CONTROL as usize + 1..] {
        if e.prefix != FREE {
            is_prefix[e.prefix as usize] = true;
        }
    }
    free.clear();
    for code in CONTROL as usize + 1..=MAX_CODE {
        if !is_prefix[code] {
            table[code].prefix = FREE;
            free.push_back(code as u16);
        }
    }
}

fn unshrink(mut bits: Bits<impl BufRead>, out: &mut Vec<u8>, unp: u64) -> io::Result<()> {
    let mut table = vec![Lzw { prefix: FREE, pos: 0, len: 0 }; MAX_CODE + 1];
    let mut free: std::collections::VecDeque<u16> = (CONTROL as u16 + 1..=MAX_CODE as u16).collect();
    let mut size = 9;
    let Some(first) = bits.get(size)? else { return Ok(()) };
    if first >= 256 {
        return Err(bad("the first Shrink code is not a byte"));
    }
    out.push(first as u8);
    let (mut prev, mut prev_pos, mut prev_len) = (first as usize, 0, 1);
    while (out.len() as u64) < unp {
        let Some(code) = bits.get(size)? else { break };
        if code == CONTROL {
            match bits.need(size)? {
                1 if size < 13 => size += 1,
                2 => partial_clear(&mut table, &mut free),
                _ => return Err(bad("invalid Shrink control code")),
            }
            continue;
        }
        let code = code as usize;
        let start = out.len();
        if code < 256 {
            out.push(code as u8);
        } else if table[code].prefix == FREE {
            // the code about to be defined: the previous string plus its own first byte
            if free.front() != Some(&(code as u16)) {
                return Err(bad("invalid Shrink code"));
            }
            out.extend_from_within(prev_pos..prev_pos + prev_len);
            out.push(out[prev_pos]);
        } else {
            let e = table[code];
            out.extend_from_within(e.pos..e.pos + e.len);
        }
        // the previous string plus this one's first byte, where they were just output
        if let Some(new) = free.pop_front() {
            table[new as usize] = Lzw { prefix: prev as u16, pos: start - prev_len, len: prev_len + 1 };
        }
        (prev, prev_pos, prev_len) = (code, start, out.len() - start);
    }
    out.truncate(unp as usize);
    Ok(())
}

// ------------------------------------------------------------------ Reduce

const DLE: u8 = 0x90;

/// Bits of an index into a follower set of `n` bytes.
fn follower_bits(n: usize) -> u32 {
    match n {
        0 => 0,
        1..=2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        _ => 5,
    }
}

fn unreduce(mut bits: Bits<impl BufRead>, out: &mut Vec<u8>, unp: u64, factor: u32) -> io::Result<()> {
    let mut followers = vec![vec![]; 256];
    for set in followers.iter_mut().rev() {
        let n = bits.need(6)? as usize;
        if n > 32 {
            return Err(bad("follower set larger than 32"));
        }
        for _ in 0..n {
            set.push(bits.need(8)? as u8);
        }
    }
    let mut last = 0u8;
    // the next byte of the intermediate stream: a follower of the last one, or a literal
    let mut next = |bits: &mut Bits<_>| -> io::Result<Option<u8>> {
        let set: &Vec<u8> = &followers[last as usize];
        let b = if set.is_empty() || bits.get(1)? == Some(1) {
            bits.get(8)?.map(|b| b as u8)
        } else {
            match bits.get(follower_bits(set.len()))? {
                Some(i) if (i as usize) < set.len() => Some(set[i as usize]),
                Some(_) => return Err(bad("follower index out of range")),
                None => None,
            }
        };
        if let Some(b) = b {
            last = b;
        }
        Ok(b)
    };
    let len_mask = 0xffu32 >> factor;
    while (out.len() as u64) < unp {
        let Some(b) = next(&mut bits)? else { break };
        if b != DLE {
            out.push(b);
            continue;
        }
        let v = next(&mut bits)?.ok_or(io::ErrorKind::UnexpectedEof)? as u32;
        if v == 0 {
            out.push(DLE);
            continue;
        }
        let mut len = v & len_mask;
        if len == len_mask {
            len += next(&mut bits)?.ok_or(io::ErrorKind::UnexpectedEof)? as u32;
        }
        let low = next(&mut bits)?.ok_or(io::ErrorKind::UnexpectedEof)? as u32;
        let dist = ((v >> (8 - factor)) << 8 | low) + 1;
        copy_back(out, dist as usize, len as usize + 3, unp);
    }
    Ok(())
}

// ------------------------------------------------------------------ Implode

/// A Shannon-Fano code as a canonical Huffman code (decoded with inverted bits).
struct Tree {
    count: [u16; 17],
    symbol: Vec<u16>,
}

/// A tree as stored: its byte count - 1, then bytes of (count - 1, length - 1) nibbles.
fn read_tree(bits: &mut Bits<impl BufRead>, symbols: usize) -> io::Result<Tree> {
    let bytes = bits.need(8)? + 1;
    let mut lengths = Vec::with_capacity(symbols);
    for _ in 0..bytes {
        let b = bits.need(8)?;
        let (count, len) = ((b >> 4) + 1, (b & 0x0f) + 1);
        lengths.extend(std::iter::repeat_n(len as u8, count as usize));
    }
    if lengths.len() != symbols {
        return Err(bad("Implode tree of the wrong size"));
    }
    let mut count = [0u16; 17];
    lengths.iter().for_each(|&l| count[l as usize] += 1);
    let mut left = 1i32;
    for &c in &count[1..] {
        left = (left << 1) - c as i32;
        if left < 0 {
            return Err(bad("over-subscribed Implode tree"));
        }
    }
    if left != 0 {
        return Err(bad("incomplete Implode tree"));
    }
    let mut offs = [0u16; 18];
    for len in 1..=16 {
        offs[len + 1] = offs[len] + count[len];
    }
    let mut symbol = vec![0u16; symbols];
    for (s, &l) in lengths.iter().enumerate() {
        symbol[offs[l as usize] as usize] = s as u16;
        offs[l as usize] += 1;
    }
    Ok(Tree { count, symbol })
}

fn decode(bits: &mut Bits<impl BufRead>, t: &Tree) -> io::Result<u16> {
    let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
    for &count in &t.count[1..] {
        code |= (bits.need(1)? ^ 1) as i32;
        let count = count as i32;
        if code - count < first {
            return Ok(t.symbol[(index + code - first) as usize]);
        }
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    Err(bad("invalid Implode code"))
}

fn explode(mut bits: Bits<impl BufRead>, out: &mut Vec<u8>, unp: u64, flags: u16) -> io::Result<()> {
    let literals = if flags & IMPLODE_LITERALS != 0 { Some(read_tree(&mut bits, 256)?) } else { None };
    let lengths = read_tree(&mut bits, 64)?;
    let distances = read_tree(&mut bits, 64)?;
    let low_bits = if flags & IMPLODE_8K != 0 { 7 } else { 6 };
    let min_len = if literals.is_some() { 3 } else { 2 };
    while (out.len() as u64) < unp {
        if bits.need(1)? == 1 {
            let b = match &literals {
                Some(t) => decode(&mut bits, t)? as u8,
                None => bits.need(8)? as u8,
            };
            out.push(b);
            continue;
        }
        let low = bits.need(low_bits)?;
        let dist = ((decode(&mut bits, &distances)? as u32) << low_bits | low) + 1;
        let mut len = decode(&mut bits, &lengths)? as u32;
        if len == 63 {
            len += bits.need(8)?;
        }
        copy_back(out, dist as usize, (len + min_len) as usize, unp);
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    //! Encoders for the tests: greedy, simple, and written from the format
    //! descriptions, not from the decoders above.
    use super::*;
    use std::collections::{HashMap, VecDeque};

    struct BitOut {
        out: Vec<u8>,
        buf: u64,
        n: u32,
    }

    impl BitOut {
        fn new() -> Self {
            BitOut { out: vec![], buf: 0, n: 0 }
        }
        fn put(&mut self, v: u32, n: u32) {
            self.buf |= (v as u64) << self.n;
            self.n += n;
            while self.n >= 8 {
                self.out.push(self.buf as u8);
                self.buf >>= 8;
                self.n -= 8;
            }
        }
        /// A code, most significant bit first.
        fn code(&mut self, code: u32, len: u32) {
            for i in (0..len).rev() {
                self.put((code >> i) & 1, 1);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.n > 0 {
                self.out.push(self.buf as u8);
            }
            self.out
        }
    }

    pub fn compress(method: u16, plain: &[u8]) -> Vec<u8> {
        match method {
            SHRINK => shrink(plain),
            2..=5 => reduce(plain, (method - 1) as u32),
            _ => implode(plain, IMPLODE_8K | IMPLODE_LITERALS),
        }
    }

    /// LZW: a string's code is sent when the next byte no longer extends it;
    /// the string plus that byte becomes the next free code. The code size
    /// grows when a code needs it; a full table is partially cleared.
    fn shrink(data: &[u8]) -> Vec<u8> {
        let mut bits = BitOut::new();
        let mut size = 9;
        let send = |bits: &mut BitOut, code: u32, size: &mut u32| {
            while code >= 1 << *size {
                bits.put(CONTROL, *size);
                bits.put(1, *size);
                *size += 1;
            }
            bits.put(code, *size);
        };
        let mut strings: HashMap<Vec<u8>, u16> = HashMap::new();
        let mut table: Vec<Option<(u16, Vec<u8>)>> = vec![None; MAX_CODE + 1];
        let mut free: VecDeque<u16> = (257..=MAX_CODE as u16).collect();
        let code_of = |s: &[u8], strings: &HashMap<Vec<u8>, u16>| if s.len() == 1 { s[0] as u16 } else { strings[s] };
        let Some((&first, rest)) = data.split_first() else { return vec![] };
        let mut w = vec![first];
        for &c in rest {
            let mut wc = w.clone();
            wc.push(c);
            if strings.contains_key(&wc) {
                w = wc;
                continue;
            }
            let code = code_of(&w, &strings);
            send(&mut bits, code as u32, &mut size);
            if free.is_empty() {
                send(&mut bits, CONTROL, &mut size);
                send(&mut bits, 2, &mut size);
                let mut is_prefix = vec![false; MAX_CODE + 1];
                table.iter().flatten().for_each(|(p, _)| is_prefix[*p as usize] = true);
                for code in 257..=MAX_CODE {
                    if !is_prefix[code] {
                        if let Some((_, s)) = table[code].take() {
                            strings.remove(&s);
                        }
                        free.push_back(code as u16);
                    }
                }
            }
            if let Some(new) = free.pop_front() {
                table[new as usize] = Some((code, wc.clone()));
                strings.insert(wc, new);
            }
            w = vec![c];
        }
        let code = code_of(&w, &strings);
        send(&mut bits, code as u32, &mut size);
        bits.finish()
    }

    /// Back-references (DLE, then length/distance bytes) over follower sets
    /// of each byte's most frequent successors.
    fn reduce(data: &[u8], factor: u32) -> Vec<u8> {
        let len_mask = 0xffusize >> factor;
        let max_dist = 256usize << factor;
        let mut mid = vec![];
        let mut i = 0;
        while i < data.len() {
            let best = (1..=max_dist.min(i))
                .map(|d| (d, (0..data.len() - i).take_while(|&j| data[i + j] == data[i + j - d]).take(len_mask + 255 + 3).count()))
                .max_by_key(|&(d, l)| (l, std::cmp::Reverse(d)));
            match best {
                // a length 3 with a distance below 257 would be the byte 0 (a literal DLE)
                Some((d, l)) if l >= 4 || (l == 3 && d > 256) => {
                    let v = ((d - 1) >> 8 << (8 - factor)) | (l - 3).min(len_mask);
                    mid.extend([DLE, v as u8]);
                    if l - 3 >= len_mask {
                        mid.push((l - 3 - len_mask) as u8);
                    }
                    mid.push((d - 1) as u8);
                    i += l;
                }
                _ => {
                    mid.push(data[i]);
                    if data[i] == DLE {
                        mid.push(0);
                    }
                    i += 1;
                }
            }
        }
        let mut counts = vec![HashMap::new(); 256];
        let mut last = 0u8;
        for &b in &mid {
            *counts[last as usize].entry(b).or_insert(0usize) += 1;
            last = b;
        }
        // a varied mix: sets of 0 to 32 bytes
        let sets: Vec<Vec<u8>> = counts
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let mut v: Vec<(u8, usize)> = c.iter().map(|(&b, &n)| (b, n)).collect();
                v.sort_by_key(|&(b, n)| (std::cmp::Reverse(n), b));
                v.truncate([32, 5, 1, 0, 17][j % 5]);
                v.into_iter().map(|(b, _)| b).collect()
            })
            .collect();
        let mut bits = BitOut::new();
        for set in sets.iter().rev() {
            bits.put(set.len() as u32, 6);
            set.iter().for_each(|&b| bits.put(b as u32, 8));
        }
        let mut last = 0u8;
        for &b in &mid {
            let set = &sets[last as usize];
            match set.iter().position(|&x| x == b) {
                _ if set.is_empty() => bits.put(b as u32, 8),
                Some(i) => {
                    bits.put(0, 1);
                    bits.put(i as u32, follower_bits(set.len()));
                }
                None => {
                    bits.put(1, 1);
                    bits.put(b as u32, 8);
                }
            }
            last = b;
        }
        bits.finish()
    }

    /// Huffman code lengths for these counts (each symbol at least once),
    /// all-equal ones if the longest would pass 16 bits.
    fn lengths(counts: &[usize]) -> Vec<u8> {
        let n = counts.len();
        let mut nodes: Vec<(usize, Vec<usize>)> = counts.iter().enumerate().map(|(s, &c)| (c + 1, vec![s])).collect();
        let mut len = vec![0u8; n];
        while nodes.len() > 1 {
            nodes.sort_by_key(|x| std::cmp::Reverse(x.0));
            let (a, b) = (nodes.pop().unwrap(), nodes.pop().unwrap());
            a.1.iter().chain(&b.1).for_each(|&s| len[s] += 1);
            nodes.push((a.0 + b.0, [a.1, b.1].concat()));
        }
        if len.iter().any(|&l| l > 16) {
            return vec![n.trailing_zeros() as u8; n];
        }
        len
    }

    /// Canonical codes with every bit inverted, as (code, length) per symbol.
    fn codes(lengths: &[u8]) -> Vec<(u32, u32)> {
        let mut next = [0u32; 18];
        let mut count = [0u32; 17];
        lengths.iter().for_each(|&l| count[l as usize] += 1);
        for len in 1..=16 {
            next[len + 1] = (next[len] + count[len]) << 1;
        }
        lengths
            .iter()
            .map(|&l| {
                let c = next[l as usize];
                next[l as usize] += 1;
                (!c & ((1 << l) - 1), l as u32)
            })
            .collect()
    }

    fn write_tree(bits: &mut BitOut, lengths: &[u8]) {
        let mut runs: Vec<(u8, u32)> = vec![];
        for &l in lengths {
            match runs.last_mut() {
                Some((len, n)) if *len == l && *n < 16 => *n += 1,
                _ => runs.push((l, 1)),
            }
        }
        bits.put(runs.len() as u32 - 1, 8);
        runs.iter().for_each(|&(l, n)| bits.put((n - 1) << 4 | (l as u32 - 1), 8));
    }

    fn implode(data: &[u8], flags: u16) -> Vec<u8> {
        let low_bits = if flags & IMPLODE_8K != 0 { 7 } else { 6 };
        let max_dist = 64usize << low_bits;
        let min_len = if flags & IMPLODE_LITERALS != 0 { 3 } else { 2 };
        // (literal) or (distance, length)
        let mut tokens = vec![];
        let mut i = 0;
        while i < data.len() {
            let best = (1..=max_dist.min(i))
                .map(|d| (d, (0..data.len() - i).take_while(|&j| data[i + j] == data[i + j - d]).take(min_len + 63 + 255).count()))
                .max_by_key(|&(d, l)| (l, std::cmp::Reverse(d)))
                .filter(|&(_, l)| l >= min_len);
            match best {
                Some((d, l)) => {
                    tokens.push(Err((d - 1, l - min_len)));
                    i += l;
                }
                None => {
                    tokens.push(Ok(data[i]));
                    i += 1;
                }
            }
        }
        let (mut lit, mut len, mut dist) = (vec![0; 256], vec![0; 64], vec![0; 64]);
        for t in &tokens {
            match *t {
                Ok(b) => lit[b as usize] += 1,
                Err((d, l)) => {
                    dist[d >> low_bits] += 1;
                    len[l.min(63)] += 1;
                }
            }
        }
        let (lit, len, dist) = (lengths(&lit), lengths(&len), lengths(&dist));
        let mut bits = BitOut::new();
        if flags & IMPLODE_LITERALS != 0 {
            write_tree(&mut bits, &lit);
        }
        write_tree(&mut bits, &len);
        write_tree(&mut bits, &dist);
        let (lit, len, dist) = (codes(&lit), codes(&len), codes(&dist));
        for t in tokens {
            match t {
                Ok(b) => {
                    bits.put(1, 1);
                    if flags & IMPLODE_LITERALS != 0 {
                        bits.code(lit[b as usize].0, lit[b as usize].1);
                    } else {
                        bits.put(b as u32, 8);
                    }
                }
                Err((d, l)) => {
                    bits.put(0, 1);
                    bits.put((d & ((1 << low_bits) - 1)) as u32, low_bits);
                    let (c, n) = dist[d >> low_bits];
                    bits.code(c, n);
                    let (c, n) = len[l.min(63)];
                    bits.code(c, n);
                    if l >= 63 {
                        bits.put((l - 63) as u32, 8);
                    }
                }
            }
        }
        bits.finish()
    }

    fn roundtrip(method: u16, flags: u16, plain: &[u8]) -> Vec<u8> {
        let packed = if method == IMPLODE { implode(plain, flags) } else { compress(method, plain) };
        let mut out = vec![];
        unpack(method, flags, &packed[..], &mut out, plain.len() as u64).unwrap_or_else(|e| panic!("method {method} flags {flags}: {e}"));
        out
    }

    #[test]
    fn legacy_methods_roundtrip() {
        // text, runs, and enough random bytes to fill the Shrink table (partial clears)
        let mut plain: Vec<u8> = (0..30_000u32).map(|i| b"abracadabra, the quick brown fox "[(i * i % 33) as usize]).collect();
        plain.extend(std::iter::repeat_n(0x90, 700));
        let mut x = 1u32;
        plain.extend((0..40_000).map(|_| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (x >> 20) as u8
        }));
        plain.extend_from_within(..5000);
        for method in SHRINK..=5 {
            assert!(roundtrip(method, 0, &plain) == plain, "method {method}");
        }
        for flags in [0, IMPLODE_8K, IMPLODE_LITERALS, IMPLODE_8K | IMPLODE_LITERALS] {
            assert!(roundtrip(IMPLODE, flags, &plain[..20_000]) == plain[..20_000], "implode flags {flags}");
        }
    }
}
