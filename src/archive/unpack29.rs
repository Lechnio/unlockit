// Author: Lechnio (https://github.com/Lechnio)
//! RAR 2.9 decompression (files with unp_ver 29 and 36): LZ77 with Huffman
//! tables, PPMd var.H, and the standard RarVM filters (E8, E8E9, Itanium,
//! delta, RGB, audio) recognised by the CRC of their code; there is no general
//! VM, so a file with any other filter program is reported as undecodable.
//!
//! Written from the format as libarchive's RAR reader and the format notes
//! describe it. Positions in the output are absolute (a 64-bit count of bytes
//! decoded so far); the 4 MB window, the largest a RAR 2.9 dictionary can
//! be, holds the history and the bytes not yet written out.

use super::ppmd::{ByteIn, PPMd7, RangeDecoder, RangeState};
use std::cell::RefCell;

/// Decrypted input, delivered piece by piece.
pub(crate) trait Source {
    /// Appends the next bytes to `out`; false when nothing is left.
    fn fill(&mut self, out: &mut Vec<u8>) -> bool;
}

impl Source for &[u8] {
    fn fill(&mut self, out: &mut Vec<u8>) -> bool {
        out.extend_from_slice(self);
        let had = !self.is_empty();
        *self = &[];
        had
    }
}

const NC: usize = 299;
const DC: usize = 60;
const LDC: usize = 17;
const RC: usize = 28;
const BC: usize = 20;
const TABLE_SIZE: usize = NC + DC + LDC + RC;

const WINDOW: usize = 1 << 22;
const WINDOW_MASK: u64 = WINDOW as u64 - 1;
/// Room kept free in the window: more than the longest match (255 + 32).
const WINDOW_SLACK: u64 = 0x1000;

const VM_MEMSIZE: u32 = 0x40000;
const VM_MEMMASK: u32 = VM_MEMSIZE - 1;
const VM_GLOBALADDR: u32 = 0x3C000;
const VM_GLOBALSIZE: u32 = 0x2000;
const VM_FIXEDGLOBALSIZE: u32 = 0x40;
const MAX_FILTERS: usize = 8192;

const LDECODE: [u32; 28] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224];
const LBITS: [u32; 28] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5];
const SDDECODE: [u32; 8] = [0, 4, 8, 16, 32, 64, 128, 192];
const SDBITS: [u32; 8] = [2, 2, 3, 4, 5, 6, 6, 6];

/// Distance slots: 4 of 0 extra bits, 2 each of 1..=15, 14 of 16 and 12 of 18.
const fn distance_slots() -> ([u32; DC], [u32; DC]) {
    const COUNTS: [usize; 19] = [4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 14, 0, 12];
    let (mut base, mut bits) = ([0u32; DC], [0u32; DC]);
    let (mut dist, mut slot, mut len) = (0u32, 0, 0);
    while len < COUNTS.len() {
        let mut j = 0;
        while j < COUNTS[len] {
            base[slot] = dist;
            bits[slot] = len as u32;
            dist += 1 << len;
            slot += 1;
            j += 1;
        }
        len += 1;
    }
    (base, bits)
}
const DSLOTS: ([u32; DC], [u32; DC]) = distance_slots();

/// The verdict on a stream.
#[derive(Debug, PartialEq)]
enum Stop {
    /// `unp_size` bytes decoded, or the stream's end-of-file mark.
    Done,
    /// The input ran out before that.
    Overrun,
    /// Not a valid stream.
    Bad,
    /// The first try's small PPM model ran out of memory.
    Undecided,
}

type Step = Result<(), Stop>;

/// The memory of the first try's PPM model: the smallest a RAR file can ask for.
const PROBE_MODEL_MEM: u32 = 1 << 20;

/// Decompresses the file (`src()` gives its decrypted data, from the start)
/// and returns the CRC-32 of its `unp_size` bytes, or `None` if the stream is
/// invalid or ends early. A wrong key mostly fails in the first tables
/// (LZ) or within a few thousand symbols (PPM).
///
/// A PPM model first gets a small memory, reused from one call to the next,
/// instead of the (up to 256 MB) the file asks for: a model decodes the same
/// in any memory until that runs out. Only if the small one runs out is the
/// file decoded again, with the memory it asks for.
pub(crate) fn unpack_crc<S: Source>(src: impl FnMut() -> S, unp_size: u64) -> Option<u32> {
    unpack_with(src, unp_size, false).map(|u| u.crc.clone().finalize())
}

fn unpack_with<S: Source>(mut src: impl FnMut() -> S, unp_size: u64, keep: bool) -> Option<Unpacker<S>> {
    for probe in [true, false] {
        let mut u = Unpacker::new(src(), unp_size);
        u.probe = probe;
        #[cfg(test)]
        if keep {
            u.keep = Some(vec![]);
        }
        let _ = keep;
        match u.run() {
            Stop::Done if u.emitted >= unp_size => return Some(u),
            Stop::Undecided => {}
            _ => return None,
        }
    }
    None
}

/// The decompressed file itself (tests).
#[cfg(test)]
pub(crate) fn unpack(src: &[u8], unp_size: u64) -> Option<Vec<u8>> {
    unpack_with(|| src, unp_size, true).and_then(|mut u| u.keep.take())
}

// ------------------------------------------------------------------ input

/// The bit reader (most significant bit first) over the decrypted bytes.
struct Input<S> {
    buf: Vec<u8>,
    pos: usize,
    bit: u32,
    src: S,
    /// The source has nothing more.
    done: bool,
}

impl<S: Source> Input<S> {
    /// At least `n` bytes from `pos` in `buf`, unless the input ends first.
    fn ensure(&mut self, n: usize) -> bool {
        while self.buf.len() < self.pos + n {
            if self.done {
                return false;
            }
            if self.pos > 1 << 16 {
                self.buf.drain(..self.pos);
                self.pos = 0;
            }
            self.done = !self.src.fill(&mut self.buf);
        }
        true
    }

    /// The next 16 bits (zeros past the end), without consuming them.
    #[inline]
    fn peek16(&mut self) -> u32 {
        if self.pos + 3 > self.buf.len() {
            self.ensure(3);
        }
        let g = |i: usize| self.buf.get(self.pos + i).copied().unwrap_or(0) as u32;
        (((g(0) << 16) | (g(1) << 8) | g(2)) >> (8 - self.bit)) & 0xFFFF
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        self.bit += n;
        self.pos += (self.bit >> 3) as usize;
        self.bit &= 7;
    }

    #[inline]
    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek16() >> (16 - n);
        self.skip(n);
        v
    }

    fn align(&mut self) {
        if self.bit != 0 {
            self.skip(8 - self.bit);
        }
    }

    /// Consumed more than the input holds.
    fn overrun(&mut self) -> bool {
        let need = self.pos + (self.bit > 0) as usize;
        need > self.buf.len() && !self.ensure(need - self.pos)
    }
}

impl<S: Source> ByteIn for Input<S> {
    #[inline]
    fn byte(&mut self) -> u8 {
        if self.pos >= self.buf.len() && !self.ensure(1) {
            self.pos += 1; // remembered as an overrun
            return 0;
        }
        self.pos += 1;
        self.buf[self.pos - 1]
    }
}

// ------------------------------------------------------------------ Huffman

/// A canonical Huffman code (codes up to 15 bits, shorter ones first, equal
/// lengths in symbol order), decoded by comparing left-aligned 16-bit limits.
struct Huff {
    limit: [u32; 16],
    first: [u32; 16],
    syms: Vec<u16>,
}

impl Huff {
    fn empty() -> Self {
        Huff { limit: [0; 16], first: [0; 16], syms: vec![] }
    }

    /// `None` for an over-subscribed code, which no encoder writes.
    fn new(lens: &[u8]) -> Option<Self> {
        let mut count = [0u32; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        if (1..16).map(|l| count[l] << (15 - l)).sum::<u32>() > 1 << 15 {
            return None;
        }
        let mut h = Huff::empty();
        let (mut upper, mut index) = (0u32, 0u32);
        for l in 1..16 {
            h.first[l] = index;
            index += count[l];
            upper += count[l] << (16 - l);
            h.limit[l] = upper;
        }
        h.syms = vec![0; index as usize];
        let mut next = h.first;
        for (sym, &l) in lens.iter().enumerate() {
            if l > 0 {
                h.syms[next[l as usize] as usize] = sym as u16;
                next[l as usize] += 1;
            }
        }
        Some(h)
    }

    /// The next symbol; `None` for a code the table does not have.
    #[inline]
    fn decode<S: Source>(&self, inp: &mut Input<S>) -> Option<usize> {
        let bits = inp.peek16();
        for l in 1..16 {
            if bits < self.limit[l] {
                let i = self.first[l] + ((bits - self.limit[l - 1]) >> (16 - l));
                inp.skip(l as u32);
                return Some(self.syms[i as usize] as usize);
            }
        }
        None
    }
}

// ------------------------------------------------------------------ filters

#[derive(Clone, Copy, PartialEq, Debug)]
enum FilterKind {
    E8,
    E8E9,
    Itanium,
    Delta,
    Rgb,
    Audio,
}

impl FilterKind {
    /// The standard filters by the length and CRC-32 of their VM code.
    fn of_code(code: &[u8]) -> Option<Self> {
        let crc = crc32fast::hash(code);
        Some(match (code.len(), crc) {
            (53, 0xad57_6887) => FilterKind::E8,
            (57, 0x3cd7_e57e) => FilterKind::E8E9,
            (120, 0x3769_893f) => FilterKind::Itanium,
            (29, 0x0e06_077d) => FilterKind::Delta,
            (149, 0x1c2c_5dc8) => FilterKind::Rgb,
            (216, 0xbc85_e701) => FilterKind::Audio,
            _ => return None,
        })
    }
}

/// A filter program the stream defined; later blocks refer to it by number.
struct FilterDef {
    kind: Option<FilterKind>,
    exec_count: u32,
}

/// A filter waiting for its block to be decoded.
struct Pending {
    kind: FilterKind,
    start: u64,
    length: u32,
    regs: [u32; 7],
}

/// MSB-first bits over a filter's code bytes, zeros past the end.
struct CodeBits<'a> {
    b: &'a [u8],
    pos: usize,
}

impl CodeBits<'_> {
    fn peek16(&self) -> u32 {
        let g = |i: usize| self.b.get((self.pos >> 3) + i).copied().unwrap_or(0) as u32;
        (((g(0) << 16) | (g(1) << 8) | g(2)) >> (8 - (self.pos & 7))) & 0xFFFF
    }
    fn bits(&mut self, n: u32) -> u32 {
        let v = self.peek16() >> (16 - n);
        self.pos += n as usize;
        v
    }
    /// RarVM's variable-length number.
    fn number(&mut self) -> u32 {
        let d = self.peek16();
        match d & 0xC000 {
            0 => {
                self.pos += 6;
                (d >> 10) & 0xF
            }
            0x4000 if d & 0x3C00 == 0 => {
                self.pos += 14;
                0xFFFF_FF00 | ((d >> 2) & 0xFF)
            }
            0x4000 => {
                self.pos += 10;
                (d >> 6) & 0xFF
            }
            0x8000 => {
                self.pos += 2;
                self.bits(16)
            }
            _ => {
                self.pos += 2;
                let hi = self.bits(16);
                hi << 16 | self.bits(16)
            }
        }
    }
}

fn le32(m: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(m[at..at + 4].try_into().unwrap())
}

fn put32(m: &mut [u8], at: usize, v: u32) {
    m[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Runs a standard filter on the VM memory; returns where its output is and how long.
fn run_filter(kind: FilterKind, r: &[u32; 7], mem: &mut [u8], file_offset: u32) -> (usize, usize) {
    let size = r[4];
    let block = (size & VM_MEMMASK) as usize;
    let ok = match kind {
        FilterKind::E8 | FilterKind::E8E9 => e8(mem, size, file_offset, kind == FilterKind::E8E9),
        FilterKind::Itanium => itanium(mem, size, file_offset),
        FilterKind::Delta => delta(mem, size, r[0]),
        FilterKind::Rgb => rgb(mem, size, r[0].wrapping_sub(3), r[1]),
        FilterKind::Audio => audio(mem, size, r[0]),
    };
    let moved = matches!(kind, FilterKind::Delta | FilterKind::Rgb | FilterKind::Audio);
    let at = if moved && ok && 2 * block <= VM_MEMSIZE as usize { block } else { 0 };
    (at, block)
}

fn e8(mem: &mut [u8], size: u32, file_offset: u32, e9: bool) -> bool {
    const FILE_SIZE: u32 = 0x100_0000;
    if !(4..=VM_MEMSIZE).contains(&size) {
        return false;
    }
    let mut cur = 0u32;
    while cur < size - 4 {
        let b = mem[cur as usize];
        cur += 1;
        if b == 0xE8 || (e9 && b == 0xE9) {
            let offset = cur.wrapping_add(file_offset);
            let addr = le32(mem, cur as usize);
            if addr & 0x8000_0000 != 0 {
                if addr.wrapping_add(offset) & 0x8000_0000 == 0 {
                    put32(mem, cur as usize, addr.wrapping_add(FILE_SIZE));
                }
            } else if addr.wrapping_sub(FILE_SIZE) & 0x8000_0000 != 0 {
                put32(mem, cur as usize, addr.wrapping_sub(offset));
            }
            cur += 4;
        }
    }
    true
}

fn itanium(mem: &mut [u8], size: u32, file_offset: u32) -> bool {
    const MASKS: [u8; 16] = [4, 4, 6, 6, 0, 0, 7, 7, 4, 4, 0, 0, 4, 4, 0, 0];
    if !(21..=VM_MEMSIZE).contains(&size) {
        return false;
    }
    let get = |d: &[u8], pos: usize, n: u32| (le32(d, pos / 8) >> (pos & 7)) & (u32::MAX >> (32 - n));
    let set = |d: &mut [u8], v: u32, pos: usize, n: u32| {
        let (at, shift) = (pos / 8, pos & 7);
        let mut and = !((u32::MAX >> (32 - n)) << shift);
        let mut v = v << shift;
        for b in &mut d[at..at + 4] {
            *b &= and as u8;
            *b |= v as u8;
            and = (and >> 8) | 0xFF00_0000;
            v >>= 8;
        }
    };
    let (mut cur, mut offset) = (0u32, file_offset >> 4);
    while cur < size - 21 {
        // a 16-byte bundle; its last fields are read as 32-bit words reaching past it
        let d = &mut mem[cur as usize..cur as usize + 20];
        let byte = (d[0] & 0x1F) as i32 - 0x10;
        if byte >= 0 {
            let mask = MASKS[byte as usize];
            for i in 0..3 {
                if mask & (1 << i) != 0 {
                    let start = i * 41 + 5;
                    if get(d, start + 37, 4) == 5 {
                        let v = get(d, start + 13, 20);
                        set(d, v.wrapping_sub(offset) & 0xFFFFF, start + 13, 20);
                    }
                }
            }
        }
        cur += 16;
        offset = offset.wrapping_add(1);
    }
    true
}

fn delta(mem: &mut [u8], size: u32, channels: u32) -> bool {
    if size > VM_MEMSIZE / 2 || channels > 1024 || channels == 0 {
        return false;
    }
    let (size, channels) = (size as usize, channels as usize);
    let mut src = 0;
    for ch in 0..channels {
        let mut prev = 0u8;
        for dst in (size + ch..2 * size).step_by(channels) {
            prev = prev.wrapping_sub(mem[src]);
            mem[dst] = prev;
            src += 1;
        }
    }
    true
}

fn rgb(mem: &mut [u8], size: u32, width: u32, pos_r: u32) -> bool {
    if !(3..=VM_MEMSIZE / 2).contains(&size) || width > size || pos_r > 2 {
        return false;
    }
    let (size, width) = (size as usize, width as usize);
    let mut src = 0;
    for ch in 0..3 {
        let mut prev = 0u32;
        for i in (ch..size).step_by(3) {
            let predicted = if i >= width + 3 {
                let upper = mem[size + i - width] as i32;
                let upper_left = mem[size + i - width - 3] as i32;
                let p = prev as i32;
                let pa = (upper - upper_left).abs();
                let pb = (p - upper_left).abs();
                let pc = (p + upper - 2 * upper_left).abs();
                if pa <= pb && pa <= pc {
                    prev
                } else if pb <= pc {
                    upper as u32
                } else {
                    upper_left as u32
                }
            } else {
                prev
            };
            prev = (predicted as u8).wrapping_sub(mem[src]) as u32;
            mem[size + i] = prev as u8;
            src += 1;
        }
    }
    let mut i = pos_r as usize;
    while i + 2 < size {
        let g = mem[size + i + 1];
        mem[size + i] = mem[size + i].wrapping_add(g);
        mem[size + i + 2] = mem[size + i + 2].wrapping_add(g);
        i += 3;
    }
    true
}

fn audio(mem: &mut [u8], size: u32, channels: u32) -> bool {
    if size > VM_MEMSIZE / 2 || channels > 128 || channels == 0 {
        return false;
    }
    let (size, channels) = (size as usize, channels as usize);
    let mut src = 0;
    for ch in 0..channels {
        let (mut prev_byte, mut prev_delta) = (0u32, 0i32);
        let mut dif = [0u32; 7];
        let (mut d1, mut d2) = (0i32, 0i32);
        let (mut k1, mut k2, mut k3) = (0i32, 0i32, 0i32);
        for (count, i) in (ch..size).step_by(channels).enumerate() {
            let d3 = d2;
            d2 = prev_delta.wrapping_sub(d1);
            d1 = prev_delta;
            let mix = k1.wrapping_mul(d1).wrapping_add(k2.wrapping_mul(d2)).wrapping_add(k3.wrapping_mul(d3));
            let predicted = (8 * prev_byte).wrapping_add(mix as u32);
            let predicted = ((predicted >> 3) & 0xFF).wrapping_sub(mem[src] as u32);
            let cur = mem[src] as i8 as i32;
            src += 1;
            mem[size + i] = predicted as u8;
            prev_delta = predicted.wrapping_sub(prev_byte) as u8 as i8 as i32;
            prev_byte = predicted & 0xFF;
            let d = cur << 3;
            for (j, v) in [d, d - d1, d + d1, d - d2, d + d2, d - d3, d + d3].into_iter().enumerate() {
                dif[j] = dif[j].wrapping_add(v.unsigned_abs());
            }
            if count & 0x1F == 0 {
                let (mut min, mut best) = (dif[0], 0);
                for (j, &d) in dif.iter().enumerate().skip(1) {
                    if d < min {
                        min = d;
                        best = j;
                    }
                }
                dif = [0; 7];
                match best {
                    1 if k1 >= -16 => k1 -= 1,
                    2 if k1 < 16 => k1 += 1,
                    3 if k2 >= -16 => k2 -= 1,
                    4 if k2 < 16 => k2 += 1,
                    5 if k3 >= -16 => k3 -= 1,
                    6 if k3 < 16 => k3 += 1,
                    _ => {}
                }
            }
        }
    }
    true
}

// ------------------------------------------------------------------ the decoder

thread_local! {
    /// The 4 MB window, reused from one candidate to the next.
    static WINDOW_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// The cheap test's PPM model, reused.
    static PROBE_MODEL: RefCell<Option<Box<PPMd7>>> = const { RefCell::new(None) };
}

struct Unpacker<S> {
    inp: Input<S>,
    unp_size: u64,
    win: Vec<u8>,
    /// Bytes decoded, and how many of them went through the window's output.
    pos: u64,
    written: u64,
    emitted: u64,
    crc: crc32fast::Hasher,
    #[cfg(test)]
    keep: Option<Vec<u8>>,

    old_dist: [u32; 4],
    last_length: u32,
    prev_low_dist: u32,
    low_dist_rep: u32,
    old_table: [u8; TABLE_SIZE],
    ld: Huff,
    dd: Huff,
    ldd: Huff,
    rd: Huff,

    ppm_block: bool,
    ppm: Option<Box<PPMd7>>,
    ppm_rc: RangeState,
    ppm_esc: u8,
    /// The first try (`unpack_with`): PPM decodes with `PROBE_MODEL`.
    probe: bool,

    filters: Vec<FilterDef>,
    old_lengths: Vec<u32>,
    last_filter: usize,
    pending: Vec<Pending>,
    vm: Vec<u8>,
}

impl<S> Drop for Unpacker<S> {
    fn drop(&mut self) {
        let win = std::mem::take(&mut self.win);
        if win.len() == WINDOW {
            WINDOW_BUF.with_borrow_mut(|w| *w = win);
        }
        if self.probe && self.ppm.is_some() {
            PROBE_MODEL.with_borrow_mut(|m| *m = self.ppm.take());
        }
    }
}

impl<S: Source> Unpacker<S> {
    fn new(src: S, unp_size: u64) -> Self {
        Unpacker {
            inp: Input { buf: Vec::new(), pos: 0, bit: 0, src, done: false },
            unp_size,
            win: Vec::new(),
            pos: 0,
            written: 0,
            emitted: 0,
            crc: crc32fast::Hasher::new(),
            #[cfg(test)]
            keep: None,
            old_dist: [0; 4],
            last_length: 0,
            prev_low_dist: 0,
            low_dist_rep: 0,
            old_table: [0; TABLE_SIZE],
            ld: Huff::empty(),
            dd: Huff::empty(),
            ldd: Huff::empty(),
            rd: Huff::empty(),
            ppm_block: false,
            ppm: None,
            ppm_rc: RangeState::default(),
            ppm_esc: 2,
            probe: false,
            filters: vec![],
            old_lengths: vec![],
            last_filter: 0,
            pending: vec![],
            vm: vec![],
        }
    }

    fn run(&mut self) -> Stop {
        match self.decode() {
            Ok(()) | Err(Stop::Done) => {}
            Err(stop) => return stop,
        }
        if self.inp.overrun() && self.pos < self.unp_size {
            return Stop::Overrun;
        }
        match self.flush() {
            Ok(()) => Stop::Done,
            Err(stop) => stop,
        }
    }

    fn decode(&mut self) -> Step {
        self.read_tables()?;
        while self.pos < self.unp_size {
            if self.inp.overrun() {
                return Err(Stop::Overrun);
            }
            if self.pos - self.written > WINDOW as u64 - WINDOW_SLACK {
                self.flush()?;
                if self.pos - self.written > WINDOW as u64 - WINDOW_SLACK {
                    return Err(Stop::Bad); // a filter block larger than the window
                }
            }
            if self.ppm_block { self.ppm_step()? } else { self.lz_step()? }
        }
        Ok(())
    }

    // -------------------------------------------------------------- output

    #[inline]
    fn put(&mut self, b: u8) {
        if self.win.is_empty() {
            self.alloc_window();
        }
        self.win[(self.pos & WINDOW_MASK) as usize] = b;
        self.pos += 1;
    }

    fn alloc_window(&mut self) {
        self.win = WINDOW_BUF.with_borrow_mut(std::mem::take);
        if self.win.len() != WINDOW {
            self.win = vec![0; WINDOW];
        }
    }

    /// Copies `len` bytes from `dist` back; before the start of the file the
    /// window reads as zeros.
    fn copy(&mut self, len: u32, dist: u32) {
        if self.win.is_empty() {
            self.alloc_window();
        }
        let dist = dist as u64;
        for _ in 0..len {
            let b = if dist > self.pos { 0 } else { self.win[((self.pos - dist) & WINDOW_MASK) as usize] };
            self.win[(self.pos & WINDOW_MASK) as usize] = b;
            self.pos += 1;
        }
    }

    fn emit(&mut self, data: &[u8]) {
        let take = (self.unp_size.saturating_sub(self.emitted)).min(data.len() as u64) as usize;
        self.crc.update(&data[..take]);
        #[cfg(test)]
        if let Some(k) = &mut self.keep {
            k.extend_from_slice(&data[..take]);
        }
        self.emitted += data.len() as u64;
    }

    /// Writes out the window from `from` to `to` (absolute positions).
    fn emit_window(&mut self, from: u64, to: u64) {
        let mut at = from;
        while at < to {
            let i = (at & WINDOW_MASK) as usize;
            let n = ((to - at) as usize).min(WINDOW - i);
            let win = std::mem::take(&mut self.win);
            self.emit(&win[i..i + n]);
            self.win = win;
            at += n as u64;
        }
    }

    /// Writes out what is decoded, through the filters whose blocks are complete.
    fn flush(&mut self) -> Step {
        let mut i = 0;
        while i < self.pending.len() {
            let (start, length) = (self.pending[i].start, self.pending[i].length);
            if start < self.written {
                self.pending.remove(i); // overlaps what is written: never applied
                continue;
            }
            if start >= self.pos {
                i += 1;
                continue;
            }
            self.emit_window(self.written, start);
            self.written = start;
            if start + length as u64 > self.pos {
                return Ok(()); // the block is not decoded yet
            }
            if self.vm.is_empty() {
                self.vm = vec![0; VM_MEMSIZE as usize + 4];
            }
            let n = length.min(VM_MEMSIZE) as u64;
            for k in 0..n {
                self.vm[k as usize] = self.win[((start + k) & WINDOW_MASK) as usize];
            }
            let f = self.pending.remove(i);
            let (mut at, mut size) = run_filter(f.kind, &f.regs, &mut self.vm, self.emitted as u32);
            while let Some(next) = self.pending.get(i)
                && next.start == start
                && next.length as usize == size
            {
                self.vm.copy_within(at..at + size, 0);
                let next = self.pending.remove(i);
                (at, size) = run_filter(next.kind, &next.regs, &mut self.vm, self.emitted as u32);
            }
            let vm = std::mem::take(&mut self.vm);
            self.emit(&vm[at..at + size]);
            self.vm = vm;
            self.written = start + length as u64;
        }
        self.emit_window(self.written, self.pos);
        self.written = self.pos;
        Ok(())
    }

    // -------------------------------------------------------------- tables

    fn read_tables(&mut self) -> Step {
        self.inp.align();
        let head = self.inp.peek16();
        if head & 0x8000 != 0 {
            self.ppm_block = true;
            return self.init_ppm();
        }
        self.ppm_block = false;
        self.prev_low_dist = 0;
        self.low_dist_rep = 0;
        if head & 0x4000 == 0 {
            self.old_table = [0; TABLE_SIZE];
        }
        self.inp.skip(2);

        let mut bl = [0u8; BC];
        let mut i = 0;
        while i < BC {
            let len = self.inp.bits(4) as u8;
            if len == 15 {
                let zeros = self.inp.bits(4) as usize;
                if zeros == 0 {
                    bl[i] = 15;
                } else {
                    let end = (i + zeros + 2).min(BC);
                    bl[i..end].fill(0);
                    i = end;
                    continue;
                }
            } else {
                bl[i] = len;
            }
            i += 1;
        }
        let bd = Huff::new(&bl).ok_or(Stop::Bad)?;

        let mut table = [0u8; TABLE_SIZE];
        let mut i = 0;
        while i < TABLE_SIZE {
            if self.inp.overrun() {
                return Err(Stop::Overrun);
            }
            let n = bd.decode(&mut self.inp).ok_or(Stop::Bad)?;
            match n {
                0..16 => {
                    table[i] = (n as u8 + self.old_table[i]) & 0xF;
                    i += 1;
                }
                16..20 => {
                    let count = if n & 1 == 0 { self.inp.bits(3) + 3 } else { self.inp.bits(7) + 11 } as usize;
                    let end = (i + count).min(TABLE_SIZE);
                    if n < 18 {
                        if i == 0 {
                            return Err(Stop::Bad); // nothing to repeat
                        }
                        let prev = table[i - 1];
                        table[i..end].fill(prev);
                    } else {
                        table[i..end].fill(0);
                    }
                    i = end;
                }
                _ => return Err(Stop::Bad),
            }
        }
        if self.inp.overrun() {
            return Err(Stop::Overrun);
        }
        let (l, rest) = table.split_at(NC);
        let (d, rest) = rest.split_at(DC);
        let (ld, r) = rest.split_at(LDC);
        self.ld = Huff::new(l).ok_or(Stop::Bad)?;
        self.dd = Huff::new(d).ok_or(Stop::Bad)?;
        self.ldd = Huff::new(ld).ok_or(Stop::Bad)?;
        self.rd = Huff::new(r).ok_or(Stop::Bad)?;
        self.old_table = table;
        Ok(())
    }

    // -------------------------------------------------------------- LZ

    fn insert_old_dist(&mut self, dist: u32) {
        self.old_dist.copy_within(0..3, 1);
        self.old_dist[0] = dist;
    }

    fn lz_step(&mut self) -> Step {
        let n = self.ld.decode(&mut self.inp).ok_or(Stop::Bad)?;
        if n < 256 {
            self.put(n as u8);
            return Ok(());
        }
        if n >= 271 {
            let i = n - 271;
            let len = LDECODE[i] + 3 + self.inp.bits(LBITS[i]);
            let slot = self.dd.decode(&mut self.inp).ok_or(Stop::Bad)?;
            let bits = DSLOTS.1[slot];
            let mut dist = DSLOTS.0[slot] + 1;
            if slot > 9 {
                if bits > 4 {
                    dist += self.inp.bits(bits - 4) << 4;
                }
                if self.low_dist_rep > 0 {
                    self.low_dist_rep -= 1;
                    dist += self.prev_low_dist;
                } else {
                    let low = self.ldd.decode(&mut self.inp).ok_or(Stop::Bad)? as u32;
                    if low == 16 {
                        self.low_dist_rep = 15;
                        dist += self.prev_low_dist;
                    } else {
                        dist += low;
                        self.prev_low_dist = low;
                    }
                }
            } else {
                dist += self.inp.bits(bits);
            }
            let len = len + (dist >= 0x2000) as u32 + (dist >= 0x40000) as u32;
            self.insert_old_dist(dist);
            self.last_length = len;
            self.copy(len, dist);
            return Ok(());
        }
        match n {
            256 => self.read_end_of_block(),
            257 => self.read_vm_code(),
            258 => {
                if self.last_length != 0 {
                    self.copy(self.last_length, self.old_dist[0]);
                }
                Ok(())
            }
            259..263 => {
                let k = n - 259;
                let dist = self.old_dist[k];
                self.old_dist.copy_within(0..k, 1);
                self.old_dist[0] = dist;
                let ln = self.rd.decode(&mut self.inp).ok_or(Stop::Bad)?;
                let len = LDECODE.get(ln).ok_or(Stop::Bad)? + 2 + self.inp.bits(LBITS[ln]);
                self.last_length = len;
                self.copy(len, dist);
                Ok(())
            }
            _ => {
                let i = n - 263;
                let dist = SDDECODE[i] + 1 + self.inp.bits(SDBITS[i]);
                self.insert_old_dist(dist);
                self.last_length = 2;
                self.copy(2, dist);
                Ok(())
            }
        }
    }

    /// `Done` at the end of the file, else the tables of the next block.
    fn read_end_of_block(&mut self) -> Step {
        let b = self.inp.peek16();
        if b & 0x8000 != 0 {
            self.inp.skip(1);
            self.read_tables()
        } else {
            Err(Stop::Done)
        }
    }

    fn read_vm_code(&mut self) -> Step {
        let first = self.inp.bits(8) as u8;
        let len = match (first & 7) + 1 {
            7 => self.inp.bits(8) + 7,
            8 => self.inp.bits(16),
            n => n as u32,
        };
        if len == 0 {
            return Err(Stop::Bad);
        }
        let code: Vec<u8> = (0..len).map(|_| self.inp.bits(8) as u8).collect();
        self.add_filter(first, &code)
    }

    // -------------------------------------------------------------- PPM

    fn init_ppm(&mut self) -> Step {
        let flags = self.inp.byte();
        let reset = flags & 0x20 != 0;
        let max_mb = if reset { self.inp.byte() as u32 } else { 0 };
        if !reset && self.ppm.is_none() {
            return Err(Stop::Bad);
        }
        if flags & 0x40 != 0 {
            self.ppm_esc = self.inp.byte();
        }
        self.ppm_rc = RangeState::init(&mut self.inp);
        if reset {
            let mut order = (flags & 0x1F) as u32 + 1;
            if order > 16 {
                order = 16 + (order - 16) * 3;
            }
            if order == 1 {
                return Err(Stop::Bad);
            }
            if self.probe {
                let mut model = self.ppm.take().or_else(|| PROBE_MODEL.with_borrow_mut(Option::take));
                match &mut model {
                    Some(m) => m.reset(order),
                    None => model = PPMd7::new(order, PROBE_MODEL_MEM),
                }
                self.ppm = Some(model.ok_or(Stop::Bad)?);
            } else {
                self.ppm = None; // free the old model first
                self.ppm = Some(PPMd7::new(order, (max_mb + 1) << 20).ok_or(Stop::Bad)?);
            }
        }
        Ok(())
    }

    /// The next PPM symbol; a model error ends the file (as invalid).
    fn ppm_char(&mut self) -> Result<u8, Stop> {
        let model = self.ppm.as_mut().ok_or(Stop::Bad)?;
        let sym = model.decode_symbol(&mut RangeDecoder { st: &mut self.ppm_rc, inp: &mut self.inp });
        if self.probe && model.restarts() > 0 {
            return Err(Stop::Undecided); // the small model ran out: from here on it decodes differently
        }
        if sym < 0 {
            return Err(Stop::Bad); // SYM_END (an escape out of the root context) or SYM_ERROR; ends the file
        }
        Ok(sym as u8)
    }

    fn ppm_step(&mut self) -> Step {
        let ch = self.ppm_char()?;
        if ch != self.ppm_esc {
            self.put(ch);
            return Ok(());
        }
        match self.ppm_char()? {
            0 => self.read_tables(),
            2 => Err(Stop::Done),
            3 => {
                let first = self.ppm_char()?;
                let len = match (first & 7) + 1 {
                    7 => self.ppm_char()? as u32 + 7,
                    8 => (self.ppm_char()? as u32) << 8 | self.ppm_char()? as u32,
                    n => n as u32,
                };
                if len == 0 {
                    return Err(Stop::Bad);
                }
                let code = (0..len).map(|_| self.ppm_char()).collect::<Result<Vec<u8>, Stop>>()?;
                self.add_filter(first, &code)
            }
            4 => {
                let mut dist = 0u32;
                for _ in 0..3 {
                    dist = dist << 8 | self.ppm_char()? as u32;
                }
                let len = self.ppm_char()? as u32;
                self.copy(len + 32, dist + 2);
                Ok(())
            }
            5 => {
                let len = self.ppm_char()? as u32;
                self.copy(len + 4, 1);
                Ok(())
            }
            _ => {
                self.put(ch);
                Ok(())
            }
        }
    }

    // -------------------------------------------------------------- filters

    fn add_filter(&mut self, first: u8, code: &[u8]) -> Step {
        let mut b = CodeBits { b: code, pos: 0 };
        let mut fp = self.last_filter;
        if first & 0x80 != 0 {
            fp = b.number() as usize;
            if fp == 0 {
                self.filters.clear();
                self.old_lengths.clear();
                self.pending.clear();
            } else {
                fp -= 1;
            }
        }
        if fp > self.filters.len() || fp > MAX_FILTERS || self.pending.len() > MAX_FILTERS {
            return Err(Stop::Bad);
        }
        self.last_filter = fp;
        let new = fp == self.filters.len();
        if new {
            self.filters.push(FilterDef { kind: None, exec_count: 0 });
            self.old_lengths.push(0);
        } else {
            self.filters[fp].exec_count += 1;
        }
        let mut start = b.number();
        if first & 0x40 != 0 {
            start = start.wrapping_add(258);
        }
        let length = if first & 0x20 != 0 { b.number() } else { self.old_lengths[fp] };
        self.old_lengths[fp] = length;
        let mut regs = [0u32; 7];
        regs[3] = VM_GLOBALADDR;
        regs[4] = length;
        regs[5] = self.filters[fp].exec_count;
        if first & 0x10 != 0 {
            let mask = b.bits(7);
            for (i, r) in regs.iter_mut().enumerate() {
                if mask & (1 << i) != 0 {
                    *r = b.number();
                }
            }
        }
        if new {
            let size = b.number();
            if size == 0 || size >= 0x10000 {
                return Err(Stop::Bad);
            }
            let prog: Vec<u8> = (0..size).map(|_| b.bits(8) as u8).collect();
            self.filters[fp].kind = FilterKind::of_code(&prog);
        }
        if first & 0x08 != 0 && b.number() > VM_GLOBALSIZE - VM_FIXEDGLOBALSIZE {
            return Err(Stop::Bad); // global data for the program: the standard filters ignore it
        }
        // a program other than the standard filters needs the general RarVM
        let kind = self.filters[fp].kind.ok_or(Stop::Bad)?;
        self.pending.push(Pending { kind, start: self.pos + start as u64, length, regs });
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! A small RAR 2.9 encoder for the tests: LZ blocks with Huffman tables
    //! (literals, matches, repeated distances, filters) and PPM blocks.

    use super::*;

    /// MSB-first bit writer.
    #[derive(Default)]
    pub struct Bits {
        pub out: Vec<u8>,
        acc: u64,
        n: u32,
    }

    impl Bits {
        pub fn put(&mut self, v: u32, n: u32) {
            if n == 0 {
                return;
            }
            self.acc = self.acc << n | (v as u64 & ((1 << n) - 1));
            self.n += n;
            while self.n >= 8 {
                self.n -= 8;
                self.out.push((self.acc >> self.n) as u8);
            }
        }
        pub fn align(&mut self) {
            if self.n > 0 {
                self.put(0, 8 - self.n);
            }
        }
        pub fn finish(mut self) -> Vec<u8> {
            self.align();
            self.out
        }
    }

    /// Code lengths (at most `max` bits) for the frequencies, by package-merge-free
    /// halving: a Huffman code, then frequencies flattened until it fits.
    pub fn lengths(freq: &[u32], max: u8) -> Vec<u8> {
        let mut f: Vec<u64> = freq.iter().map(|&x| x as u64).collect();
        loop {
            let mut nodes: Vec<(u64, Vec<usize>)> = f.iter().enumerate().filter(|(_, x)| **x > 0).map(|(i, &x)| (x, vec![i])).collect();
            let mut lens = vec![0u8; f.len()];
            if nodes.len() == 1 {
                lens[nodes[0].1[0]] = 1;
                return lens;
            }
            while nodes.len() > 1 {
                nodes.sort_by_key(|n| std::cmp::Reverse(n.0));
                let a = nodes.pop().unwrap();
                let b = nodes.pop().unwrap();
                for &s in a.1.iter().chain(&b.1) {
                    lens[s] += 1;
                }
                nodes.push((a.0 + b.0, [a.1, b.1].concat()));
            }
            if lens.iter().all(|&l| l <= max) {
                return lens;
            }
            f.iter_mut().filter(|x| **x > 0).for_each(|x| *x = (*x >> 1) + 1);
        }
    }

    /// Canonical codes for the lengths (the decoder's assignment).
    pub fn codes(lens: &[u8]) -> Vec<u32> {
        let mut codes = vec![0u32; lens.len()];
        let mut code = 0u32;
        for l in 1..16u8 {
            for (s, _) in lens.iter().enumerate().filter(|(_, x)| **x == l) {
                codes[s] = code;
                code += 1;
            }
            code <<= 1;
        }
        codes
    }

    /// One symbol of an LZ block.
    #[derive(Clone)]
    pub enum Sym {
        Lit(u8),
        /// A plain match: length (3..), distance.
        Match(u32, u32),
        /// Repeat the distance `OldDist[k]` with a length (2..).
        Rep(usize, u32),
        /// Repeat the last match.
        Last,
        /// A short match of length 2 (distance 1..=255).
        Short(u32),
        /// A filter: the RarVM code bytes as read by add_filter, first byte apart.
        Filter(u8, Vec<u8>),
    }

    fn put_sym(w: &mut Bits, lens: &[u8], codes: &[u32], s: usize) {
        assert!(lens[s] > 0, "symbol {s} has no code");
        w.put(codes[s], lens[s] as u32);
    }

    /// Splits `v - base` into (slot, extra bits, extra value) for a base table.
    fn slot_of(bases: &[u32], bits: &[u32], v: u32) -> (usize, u32, u32) {
        let s = bases.iter().rposition(|&b| b <= v).unwrap();
        assert!(v - bases[s] < 1 << bits[s]);
        (s, bits[s], v - bases[s])
    }

    /// The symbols as (main table symbol, then extra fields) to count the frequencies.
    struct Plan {
        main: Vec<u32>,
        dist: Vec<u32>,
        low: Vec<u32>,
        rep: Vec<u32>,
    }

    /// An LZ block for `syms`, starting with its tables (and the end-of-file mark if `last`).
    /// Distances of plain matches above slot 9 are written with their low 4 bits in the
    /// low-distance table, never with its repeat code.
    pub fn lz_block(w: &mut Bits, syms: &[Sym], last: bool) {
        let (dbase, dbits) = DSLOTS;
        let mut plan = Plan { main: vec![0; NC], dist: vec![0; DC], low: vec![0; LDC], rep: vec![0; RC] };
        for s in syms {
            match s {
                Sym::Lit(b) => plan.main[*b as usize] += 1,
                Sym::Match(len, dist) => {
                    let adj = (*dist >= 0x2000) as u32 + (*dist >= 0x40000) as u32;
                    let (ls, _, _) = slot_of(&LDECODE, &LBITS, len - 3 - adj);
                    plan.main[271 + ls] += 1;
                    let (ds, _, _) = slot_of(&dbase, &dbits, dist - 1);
                    plan.dist[ds] += 1;
                    if ds > 9 {
                        plan.low[((dist - 1 - dbase[ds]) & 15) as usize] += 1;
                    }
                }
                Sym::Rep(k, len) => {
                    plan.main[259 + k] += 1;
                    plan.rep[slot_of(&LDECODE, &LBITS, len - 2).0] += 1;
                }
                Sym::Last => plan.main[258] += 1,
                Sym::Short(d) => plan.main[263 + slot_of(&SDDECODE, &SDBITS, d - 1).0] += 1,
                Sym::Filter(..) => plan.main[257] += 1,
            }
        }
        plan.main[256] += 1;
        let mut table = lengths(&plan.main, 15);
        for (t, f) in [(&plan.dist, DC), (&plan.low, LDC), (&plan.rep, RC)] {
            let mut l = lengths(t, 15);
            l.resize(f, 0);
            table.extend(l);
        }
        // the table, coded with a bit-length code (literal lengths and zero runs)
        let mut tsyms = vec![];
        let mut i = 0;
        while i < table.len() {
            let run = table[i..].iter().take_while(|&&x| x == 0).count();
            if run >= 11 {
                let r = run.min(138);
                tsyms.push((19, r as u32 - 11, 7));
                i += r;
            } else if run >= 3 {
                tsyms.push((18, run as u32 - 3, 3));
                i += run;
            } else {
                tsyms.push((table[i] as u32, 0, 0));
                i += 1;
            }
        }
        let mut bfreq = vec![0u32; BC];
        tsyms.iter().for_each(|t| bfreq[t.0 as usize] += 1);
        let blens = lengths(&bfreq, 14); // 15 would need its escape
        let bcodes = codes(&blens);

        w.align();
        w.put(0, 2); // LZ, new table
        for &l in &blens {
            w.put(l as u32, 4);
        }
        for &(s, v, n) in &tsyms {
            put_sym(w, &blens, &bcodes, s as usize);
            w.put(v, n);
        }
        let mcodes = codes(&table[..NC]);
        let dcodes = codes(&table[NC..NC + DC]);
        let lcodes = codes(&table[NC + DC..NC + DC + LDC]);
        let rcodes = codes(&table[NC + DC + LDC..]);
        let (ml, dl, ll, rl) = (&table[..NC], &table[NC..NC + DC], &table[NC + DC..NC + DC + LDC], &table[NC + DC + LDC..]);
        for s in syms {
            match s {
                Sym::Lit(b) => put_sym(w, ml, &mcodes, *b as usize),
                Sym::Match(len, dist) => {
                    let adj = (*dist >= 0x2000) as u32 + (*dist >= 0x40000) as u32;
                    let (ls, lb, lv) = slot_of(&LDECODE, &LBITS, len - 3 - adj);
                    put_sym(w, ml, &mcodes, 271 + ls);
                    w.put(lv, lb);
                    let (ds, db, dv) = slot_of(&dbase, &dbits, dist - 1);
                    put_sym(w, dl, &dcodes, ds);
                    if ds > 9 {
                        if db > 4 {
                            w.put(dv >> 4, db - 4);
                        }
                        put_sym(w, ll, &lcodes, (dv & 15) as usize);
                    } else {
                        w.put(dv, db);
                    }
                }
                Sym::Rep(k, len) => {
                    put_sym(w, ml, &mcodes, 259 + k);
                    let (ls, lb, lv) = slot_of(&LDECODE, &LBITS, len - 2);
                    put_sym(w, rl, &rcodes, ls);
                    w.put(lv, lb);
                }
                Sym::Last => put_sym(w, ml, &mcodes, 258),
                Sym::Short(d) => {
                    let (s, b, v) = slot_of(&SDDECODE, &SDBITS, d - 1);
                    put_sym(w, ml, &mcodes, 263 + s);
                    w.put(v, b);
                }
                Sym::Filter(first, code) => {
                    put_sym(w, ml, &mcodes, 257);
                    w.put(*first as u32, 8);
                    match code.len() {
                        1..=6 => assert_eq!((first & 7) as usize + 1, code.len()),
                        7..=262 => {
                            assert_eq!(first & 7, 6);
                            w.put(code.len() as u32 - 7, 8);
                        }
                        _ => {
                            assert_eq!(first & 7, 7);
                            w.put(code.len() as u32, 16);
                        }
                    }
                    code.iter().for_each(|&c| w.put(c as u32, 8));
                }
            }
        }
        put_sym(w, ml, &mcodes, 256);
        if last {
            w.put(0, 2); // new file, no new table
        } else {
            w.put(1, 1); // new table follows
        }
    }

    /// Greedy LZ77 of `data` (literals, plain and repeated matches), as the encoder of the tests.
    pub fn lz77(data: &[u8]) -> Vec<Sym> {
        let mut syms = vec![];
        let mut i = 0;
        let mut old = [0u32; 4];
        let mut last: Option<(u32, u32)> = None;
        let mut chains: std::collections::HashMap<&[u8], Vec<usize>> = Default::default();
        let mut indexed = 0;
        while i < data.len() {
            while indexed < i && indexed + 3 <= data.len() {
                chains.entry(&data[indexed..indexed + 3]).or_default().push(indexed);
                indexed += 1;
            }
            let mut best = (0usize, 0usize);
            let near = (i.saturating_sub(64)..i).rev();
            let far = data.get(i..i + 3).and_then(|k| chains.get(k)).into_iter().flat_map(|c| c.iter().rev().take(32).copied());
            for j in near.chain(far).filter(|&j| i - j <= 0x3F_0000) {
                let l = data[j..].iter().zip(&data[i..]).take(255).take_while(|(a, b)| a == b).count();
                if l > best.0 {
                    best = (l, i - j);
                }
            }
            let (len, dist) = (best.0 as u32, best.1 as u32);
            let adj = (dist >= 0x2000) as u32 + (dist >= 0x40000) as u32;
            if len >= 3 + adj && len >= 3 {
                if last == Some((len, dist)) {
                    syms.push(Sym::Last);
                } else if let Some(k) = old.iter().position(|&d| d == dist)
                    && len >= 2
                {
                    syms.push(Sym::Rep(k, len));
                    old.copy_within(0..k, 1);
                    old[0] = dist;
                } else {
                    syms.push(Sym::Match(len, dist));
                    old.copy_within(0..3, 1);
                    old[0] = dist;
                }
                last = Some((len, dist));
                i += len as usize;
            } else if len == 2 && (1..=255).contains(&dist) {
                syms.push(Sym::Short(dist));
                old.copy_within(0..3, 1);
                old[0] = dist;
                last = Some((2, dist));
                i += 2;
            } else {
                syms.push(Sym::Lit(data[i]));
                i += 1;
            }
        }
        syms
    }

    /// A whole RAR 2.9 LZ stream of `data`.
    pub fn compress_lz(data: &[u8]) -> Vec<u8> {
        let mut w = Bits::default();
        lz_block(&mut w, &lz77(data), true);
        w.finish()
    }

    /// A RAR 2.9 PPM stream of `data` (escape char 2 doubled as "esc 1").
    pub fn compress_ppm(data: &[u8], order: u32, mem_mb: u32) -> Vec<u8> {
        use std::io::Write;
        let flags = 0x80 | 0x20 | (order - 1) as u8;
        let mut out = vec![flags, (mem_mb - 1) as u8];
        let mut enc = ppmd_rust::Ppmd7aEncoder::new(Vec::new(), order, mem_mb << 20).unwrap();
        let mut esc = vec![];
        for &b in data {
            esc.push(b);
            if b == 2 {
                esc.push(1);
            }
        }
        esc.extend([2, 2]); // end of file
        enc.write_all(&esc).unwrap();
        out.extend(enc.finish(false).unwrap());
        out
    }

    /// Text-like test data with repeats near and far.
    pub fn sample(n: usize) -> Vec<u8> {
        let words: [&[u8]; 8] = [b"alpha ", b"beta ", b"gamma\n", b"delta ", b"\x02esc ", b"epsilon ", b"zeta, ", b"eta. "];
        let mut v = vec![];
        let mut x = 7u32;
        while v.len() < n {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            if x >> 28 == 3 {
                v.extend((0..(x >> 16 & 63)).map(|i| (i * 37 + x) as u8));
            } else {
                v.extend_from_slice(words[(x >> 16) as usize & 7]);
            }
        }
        v.truncate(n);
        v
    }

    #[test]
    fn lz_roundtrip() {
        for n in [1, 2, 3, 100, 5000, 70_000] {
            let data = sample(n);
            let packed = compress_lz(&data);
            assert_eq!(unpack(packed.as_slice(), n as u64).as_deref(), Some(&data[..]), "size {n}");
        }
    }

    #[test]
    fn far_and_repeated_matches() {
        // distances past 0x2000 and 0x40000 (longer matches), low-distance codes, short matches
        let mut data = sample(300_000);
        let copy = data[1000..1300].to_vec();
        data.extend_from_slice(&copy);
        data.extend_from_within(270_000..270_100);
        let packed = compress_lz(&data);
        assert_eq!(unpack(packed.as_slice(), data.len() as u64).as_deref(), Some(&data[..]));
    }

    #[test]
    fn several_blocks_and_old_table() {
        let data = sample(3000);
        let mut w = Bits::default();
        lz_block(&mut w, &lz77(&data[..1000]), false);
        let syms: Vec<Sym> = data[1000..].iter().map(|&b| Sym::Lit(b)).collect();
        lz_block(&mut w, &syms, true);
        let packed = w.finish();
        assert_eq!(unpack(packed.as_slice(), 3000).as_deref(), Some(&data[..]));
    }

    #[test]
    fn ppm_roundtrip() {
        for (n, order, mb) in [(1, 6, 1), (4000, 6, 1), (50_000, 16, 2), (20_000, 2, 1), (30_000, 64, 8)] {
            let data = sample(n);
            let packed = compress_ppm(&data, order, mb);
            assert_eq!(unpack(packed.as_slice(), n as u64).as_deref(), Some(&data[..]), "size {n}, order {order}");
        }
    }

    #[test]
    fn ppm_model_runs_out_of_memory() {
        // 1 MB of model for 400 KB of varied data: the model restarts on the way
        let mut data = sample(400_000);
        let mut x = 1u32;
        for b in data.iter_mut().step_by(3) {
            x = x.wrapping_mul(69069).wrapping_add(1);
            *b ^= (x >> 24) as u8;
        }
        let packed = compress_ppm(&data, 32, 1);
        assert_eq!(unpack(packed.as_slice(), data.len() as u64).as_deref(), Some(&data[..]));
    }

    #[test]
    fn crc_and_truncation() {
        let data = sample(10_000);
        let packed = compress_lz(&data);
        assert_eq!(unpack_crc(|| packed.as_slice(), 10_000), Some(crc32fast::hash(&data)));
        assert_eq!(unpack_crc(|| &packed[..packed.len() / 2], 10_000), None);
        let ppm = compress_ppm(&data, 8, 1);
        assert_eq!(unpack_crc(|| ppm.as_slice(), 10_000), Some(crc32fast::hash(&data)));
        assert_eq!(unpack_crc(|| &ppm[..ppm.len() / 2], 10_000), None);
    }

    #[test]
    fn small_model_first_then_the_real_one() {
        // 300 KB of varied data in an 8 MB model: the first try's 1 MB model runs out
        let mut data = sample(300_000);
        let mut x = 3u32;
        for b in data.iter_mut().step_by(2) {
            x = x.wrapping_mul(69069).wrapping_add(1);
            *b ^= (x >> 24) as u8;
        }
        let packed = compress_ppm(&data, 16, 8);
        let mut u = Unpacker::new(packed.as_slice(), data.len() as u64);
        u.probe = true;
        assert_eq!(u.run(), Stop::Undecided);
        assert_eq!(unpack_crc(|| packed.as_slice(), data.len() as u64), Some(crc32fast::hash(&data)));
        // and a small file decodes exactly in the first try
        let small = compress_ppm(&data[..5000], 16, 8);
        let mut u = Unpacker::new(small.as_slice(), 5000);
        u.probe = true;
        assert_eq!(u.run(), Stop::Done);
        assert_eq!(u.crc.clone().finalize(), crc32fast::hash(&data[..5000]));
    }

    /// The standard filter programs are recognised by their code's CRC; the tests use a
    /// stand-in code with that length and CRC, made by fixing 4 bytes (CRC-32 is linear).
    pub fn code_with_crc(len: usize, crc: u32) -> Vec<u8> {
        let mut code = vec![0u8; len];
        // find 4 bytes at the end so that the CRC comes out right, by solving the linear map
        let base = crc32fast::hash(&code);
        let mut cols = [0u32; 32];
        for (bit, col) in cols.iter_mut().enumerate() {
            let mut c = code.clone();
            c[len - 4 + bit / 8] ^= 1 << (bit % 8);
            *col = crc32fast::hash(&c) ^ base;
        }
        // Gaussian elimination over GF(2): find x with sum(x_i * col_i) = crc ^ base
        let mut rows: Vec<(u32, u32)> = cols.iter().enumerate().map(|(i, &c)| (c, 1u32 << i)).collect();
        let mut basis: Vec<(u32, u32)> = vec![];
        for (mut v, mut m) in rows.drain(..) {
            for &(bv, bm) in &basis {
                if v ^ bv < v {
                    v ^= bv;
                    m ^= bm;
                }
            }
            if v != 0 {
                basis.push((v, m));
                basis.sort_by_key(|b| std::cmp::Reverse(b.0));
            }
        }
        let (mut want, mut x) = (crc ^ base, 0u32);
        for &(bv, bm) in &basis {
            if want ^ bv < want {
                want ^= bv;
                x ^= bm;
            }
        }
        assert_eq!(want, 0);
        code[len - 4..].copy_from_slice(&x.to_le_bytes());
        assert_eq!(crc32fast::hash(&code), crc);
        code
    }

    /// The bytes of a new filter's definition (`add_filter`'s input after the first byte).
    pub fn filter_def(kind_code: &[u8], start: u32, length: u32, regs: &[(usize, u32)]) -> (u8, Vec<u8>) {
        let mut w = Bits::default();
        let num = |w: &mut Bits, v: u32| {
            if v < 16 {
                w.put(0, 2);
                w.put(v, 4);
            } else if v < 256 {
                w.put(1, 2);
                w.put(v, 8);
            } else if v < 0x10000 {
                w.put(2, 2);
                w.put(v, 16);
            } else {
                w.put(3, 2);
                w.put(v >> 16, 16);
                w.put(v & 0xFFFF, 16);
            }
        };
        num(&mut w, 0); // filter number 0: reset, new filter
        num(&mut w, start);
        num(&mut w, length);
        let mut first = 0x80 | 0x20;
        if !regs.is_empty() {
            first |= 0x10;
            w.put(regs.iter().fold(0, |m, (i, _)| m | 1 << i), 7);
            for &(_, v) in regs {
                num(&mut w, v);
            }
        }
        num(&mut w, kind_code.len() as u32);
        kind_code.iter().for_each(|&c| w.put(c as u32, 8));
        let code = w.finish();
        let size_bits = match code.len() {
            1..=6 => code.len() as u8 - 1,
            7..=262 => 6,
            _ => 7,
        };
        (first | size_bits, code)
    }

    /// What each standard filter undoes, applied forward (the encoder's side).
    fn encode_filter(kind: FilterKind, data: &[u8], regs: &[(usize, u32)], offset: u32) -> Vec<u8> {
        let reg = |i| regs.iter().find(|r| r.0 == i).unwrap().1;
        match kind {
            FilterKind::E8 | FilterKind::E8E9 => {
                let mut d = data.to_vec();
                let mut i = 0;
                while i + 5 <= d.len() {
                    if d[i] == 0xE8 || (kind == FilterKind::E8E9 && d[i] == 0xE9) {
                        let pos = (i as u32 + 1).wrapping_add(offset);
                        let a = le32(&d, i + 1);
                        // forward: absolute -> relative inverse of the decoder for small addresses
                        assert!(a.wrapping_add(pos) < 0x100_0000);
                        put32(&mut d, i + 1, a.wrapping_add(pos));
                        i += 5;
                    } else {
                        i += 1;
                    }
                }
                d
            }
            FilterKind::Delta => {
                let ch = reg(0) as usize;
                let mut out = vec![];
                for c in 0..ch {
                    let mut prev = 0u8;
                    for &b in data.iter().skip(c).step_by(ch) {
                        out.push(prev.wrapping_sub(b));
                        prev = b;
                    }
                }
                out
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn filters_e8_and_delta() {
        // ASCII apart from the E8 calls, so that no other byte looks like one
        let mut exe: Vec<u8> = sample(3000).iter().map(|b| b & 0x7F).collect();
        for i in (0..2900).step_by(37) {
            exe[i] = 0xE8;
            exe[i + 1..i + 5].copy_from_slice(&((i as u32 * 13) & 0xFFFF).to_le_bytes());
        }
        let e8 = code_with_crc(53, 0xad57_6887);
        let delta = code_with_crc(29, 0x0e06_077d);
        assert_eq!(FilterKind::of_code(&e8), Some(FilterKind::E8));
        // the encoded stream: 100 plain bytes, then a filtered block of 2000 bytes, then the rest
        let plain_part = &exe[..100];
        let block = &exe[100..2100];
        let tail = &exe[2100..];
        for (kind, code, regs) in [(FilterKind::E8, &e8, vec![]), (FilterKind::Delta, &delta, vec![(0usize, 3u32)])] {
            let filtered = encode_filter(kind, block, &regs, 100);
            let (first, def) = filter_def(code, 0, block.len() as u32, &regs);
            let mut syms: Vec<Sym> = plain_part.iter().map(|&b| Sym::Lit(b)).collect();
            syms.push(Sym::Filter(first, def));
            syms.extend(filtered.iter().chain(tail).map(|&b| Sym::Lit(b)));
            let mut w = Bits::default();
            lz_block(&mut w, &syms, true);
            let packed = w.finish();
            let got = unpack(packed.as_slice(), exe.len() as u64).expect("decodes");
            assert!(got == exe, "{kind:?} filter output differs");
        }
    }

    #[test]
    fn filters_rgb_audio_itanium_run() {
        // no encoders for these here: check they run in bounds and are their own size
        let mut mem = vec![0u8; VM_MEMSIZE as usize + 4];
        mem.iter_mut().enumerate().for_each(|(i, b)| *b = (i * 7) as u8);
        assert_eq!(run_filter(FilterKind::Rgb, &[30, 1, 0, 0, 3000, 0, 0], &mut mem, 0), (3000, 3000));
        assert_eq!(run_filter(FilterKind::Audio, &[2, 0, 0, 0, 4000, 0, 0], &mut mem, 0), (4000, 4000));
        assert_eq!(run_filter(FilterKind::Itanium, &[0, 0, 0, 0, 4096, 0, 0], &mut mem, 160), (0, 4096));
        assert_eq!(run_filter(FilterKind::Delta, &[0, 0, 0, 0, 4000, 0, 0], &mut mem, 0), (0, 4000));
    }

    /// `cargo test --release garbage_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn garbage_cost() {
        let mut x = 5u32;
        let mut rnd = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (x >> 24) as u8
                })
                .collect()
        };
        let n = 20_000;
        for size in [20_000u64, 1 << 20] {
            let (mut t_lz, mut t_ppm, mut hist, mut undecided) = (0.0, 0.0, [0u32; 12], 0);
            for _ in 0..n {
                let g = rnd(64 << 10);
                let t = std::time::Instant::now();
                let mut u = Unpacker::new(g.as_slice(), size);
                u.probe = true;
                let stop = u.run();
                let el = t.elapsed().as_secs_f64();
                undecided += (stop == Stop::Undecided) as u32;
                if g[0] & 0x80 == 0 {
                    t_lz += el;
                } else {
                    t_ppm += el;
                    hist[(64 - u.pos.leading_zeros() as usize).min(22) / 2] += 1;
                }
            }
            println!(
                "{size} B: lz {:.2} us, ppm {:.2} us per key, {undecided} undecided; PPM stops by log4 of position: {hist:?}",
                t_lz / n as f64 * 2e6,
                t_ppm / n as f64 * 2e6
            );
        }
    }

    #[test]
    fn garbage_is_rejected_or_harmless() {
        let mut x = 99u32;
        let mut lz_valid = 0;
        for _ in 0..5000 {
            let g: Vec<u8> = (0..2000)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (x >> 24) as u8
                })
                .collect();
            // no panic, no endless loop, and LZ tables of random bits are almost never valid
            let mut u = Unpacker::new(g.as_slice(), 5000);
            let stop = u.run();
            if g[0] & 0x80 == 0 && stop != Stop::Bad {
                lz_valid += 1;
            }
            // (random data can decode to 5000 bytes now and then: the CRC rejects it)
            let _ = unpack_crc(|| g.as_slice(), 5000);
        }
        assert!(lz_valid < 10, "{lz_valid} random LZ streams decode");
    }
}
