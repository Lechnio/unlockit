// Author: Lechnio (https://github.com/Lechnio)
//! The 7-Zip filters that may follow the compression: the branch converters
//! for executables (BCJ and its relatives for other CPUs), Delta and the byte
//! swaps. Each turns machine code back into what it was before 7-Zip made it
//! more compressible. The converters follow the LZMA SDK (Bra.c, Bra86.c,
//! BraIA64.c, Delta.c) and XZ Utils (ARM64).

/// The CPU a branch converter is for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Arch {
    X86,
    Arm,
    Armt,
    Arm64,
    Ppc,
    Sparc,
    Ia64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Filter {
    /// `start`: the address the code is taken to start at (7-Zip: 0 unless set).
    Branch { arch: Arch, start: u32 },
    /// Byte i is stored as the difference to byte i - `distance`.
    Delta { distance: usize },
    /// Byte order reversed in units of 2 or 4 bytes.
    Swap(usize),
}

impl Filter {
    pub fn name(self) -> &'static str {
        match self {
            Filter::Branch { arch, .. } => match arch {
                Arch::X86 => "BCJ",
                Arch::Arm => "ARM",
                Arch::Armt => "ARMT",
                Arch::Arm64 => "ARM64",
                Arch::Ppc => "PPC",
                Arch::Sparc => "SPARC",
                Arch::Ia64 => "IA64",
            },
            Filter::Delta { .. } => "Delta",
            Filter::Swap(2) => "Swap2",
            Filter::Swap(_) => "Swap4",
        }
    }
}

/// A filter's state while a stream passes through it.
pub struct Converter {
    filter: Filter,
    encoding: bool,
    /// Bytes converted so far.
    done: u64,
    x86_state: u32,
    /// Delta: the last 256 output bytes, by position modulo 256.
    history: [u8; 256],
}

impl Converter {
    pub fn decoder(filter: Filter) -> Self {
        Converter { filter, encoding: false, done: 0, x86_state: 0, history: [0; 256] }
    }

    #[cfg(test)]
    pub fn encoder(filter: Filter) -> Self {
        Converter { encoding: true, ..Converter::decoder(filter) }
    }

    /// Converts a prefix of `data` in place and returns its length; the rest
    /// (a few bytes that may begin an instruction) must be passed again with
    /// the data that follows, or left as it is at the end of the stream.
    pub fn convert(&mut self, data: &mut [u8]) -> usize {
        let n = match self.filter {
            Filter::Branch { arch, start } => {
                let ip = start.wrapping_add(self.done as u32);
                let enc = self.encoding;
                match arch {
                    Arch::X86 => x86(data, ip, &mut self.x86_state, enc),
                    Arch::Arm => arm(data, ip, enc),
                    Arch::Armt => armt(data, ip, enc),
                    Arch::Arm64 => arm64(data, ip, enc),
                    Arch::Ppc => ppc(data, ip, enc),
                    Arch::Sparc => sparc(data, ip, enc),
                    Arch::Ia64 => ia64(data, ip, enc),
                }
            }
            Filter::Delta { distance } => {
                for (i, b) in data.iter_mut().enumerate() {
                    let at = self.done as usize + i;
                    let before = self.history[at.wrapping_sub(distance) & 0xFF];
                    let (plain, stored) = if self.encoding { (*b, b.wrapping_sub(before)) } else { (b.wrapping_add(before), b.wrapping_add(before)) };
                    self.history[at & 0xFF] = plain;
                    *b = stored;
                }
                data.len()
            }
            Filter::Swap(unit) => {
                let n = data.len() / unit * unit;
                data[..n].chunks_exact_mut(unit).for_each(|c| c.reverse());
                n
            }
        };
        self.done += n as u64;
        n
    }
}

fn test86(b: u8) -> bool {
    b == 0 || b == 0xFF
}

/// x86 CALL (E8) and JMP (E9) with a 32-bit relative address, made absolute by
/// the encoder; `state` remembers the E8/E9 bytes just before the end of the
/// previous piece.
fn x86(data: &mut [u8], ip: u32, state: &mut u32, encoding: bool) -> usize {
    const ALLOWED: [bool; 8] = [true, true, true, false, true, false, false, false];
    const BIT: [usize; 8] = [0, 1, 2, 2, 3, 3, 3, 3];
    let size = data.len();
    if size < 5 {
        return 0;
    }
    let ip = ip.wrapping_add(5);
    let limit = size - 4;
    let mut pos = 0usize;
    let mut prev_pos: isize = -1;
    let mut mask = (*state & 7) as usize;
    loop {
        while pos < limit && data[pos] & 0xFE != 0xE8 {
            pos += 1;
        }
        if pos >= limit {
            break;
        }
        let d = pos as isize - prev_pos;
        if d > 3 {
            mask = 0;
        } else {
            mask = (mask << (d - 1)) & 7;
            if mask != 0 && (!ALLOWED[mask] || test86(data[pos + 4 - BIT[mask]])) {
                prev_pos = pos as isize;
                mask = ((mask << 1) & 7) | 1;
                pos += 1;
                continue;
            }
        }
        prev_pos = pos as isize;
        if test86(data[pos + 4]) {
            let mut src = u32::from_le_bytes(data[pos + 1..pos + 5].try_into().unwrap());
            let cur = ip.wrapping_add(pos as u32);
            let dest = loop {
                let dest = if encoding { cur.wrapping_add(src) } else { src.wrapping_sub(cur) };
                if mask == 0 {
                    break dest;
                }
                let index = BIT[mask] * 8;
                if !test86((dest >> (24 - index)) as u8) {
                    break dest;
                }
                src = dest ^ ((1u32 << (32 - index)) - 1);
            };
            data[pos + 1..pos + 4].copy_from_slice(&dest.to_le_bytes()[..3]);
            data[pos + 4] = !(((dest >> 24) & 1).wrapping_sub(1)) as u8;
            pos += 5;
        } else {
            mask = ((mask << 1) & 7) | 1;
            pos += 1;
        }
    }
    let d = pos as isize - prev_pos;
    *state = if d > 3 { 0 } else { ((mask << (d - 1)) & 7) as u32 };
    pos
}

/// Converts one relative address: `src` relative to `pc` (encoding: to absolute).
fn rel(src: u32, pc: u32, encoding: bool) -> u32 {
    if encoding { pc.wrapping_add(src) } else { src.wrapping_sub(pc) }
}

/// ARM BL: 24-bit word offset, little-endian, condition "always" (0xEB).
fn arm(data: &mut [u8], ip: u32, encoding: bool) -> usize {
    let mut i = 0;
    while i + 4 <= data.len() {
        if data[i + 3] == 0xEB {
            let src = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], 0]) << 2;
            let dest = rel(src, ip.wrapping_add(i as u32 + 8), encoding) >> 2;
            data[i..i + 3].copy_from_slice(&dest.to_le_bytes()[..3]);
        }
        i += 4;
    }
    i
}

/// Thumb BL: a pair of 16-bit halves (F000 + F800) holding a 22-bit offset.
fn armt(data: &mut [u8], ip: u32, encoding: bool) -> usize {
    let mut i = 0;
    while i + 4 <= data.len() {
        if data[i + 1] & 0xF8 == 0xF0 && data[i + 3] & 0xF8 == 0xF8 {
            let src = (((data[i + 1] as u32 & 7) << 19) | ((data[i] as u32) << 11) | ((data[i + 3] as u32 & 7) << 8) | data[i + 2] as u32) << 1;
            let dest = rel(src, ip.wrapping_add(i as u32 + 4), encoding) >> 1;
            data[i + 1] = 0xF0 | ((dest >> 19) & 7) as u8;
            data[i] = (dest >> 11) as u8;
            data[i + 3] = 0xF8 | ((dest >> 8) & 7) as u8;
            data[i + 2] = dest as u8;
            i += 4;
        } else {
            i += 2;
        }
    }
    i
}

/// ARM64 BL and ADRP (the XZ / 7-Zip 23 filter).
fn arm64(data: &mut [u8], ip: u32, encoding: bool) -> usize {
    let mut i = 0;
    while i + 4 <= data.len() {
        let pc = ip.wrapping_add(i as u32);
        let instr = u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        if instr >> 26 == 0x25 {
            let pc = if encoding { pc >> 2 } else { 0u32.wrapping_sub(pc >> 2) };
            let v = 0x9400_0000 | (instr.wrapping_add(pc) & 0x03FF_FFFF);
            data[i..i + 4].copy_from_slice(&v.to_le_bytes());
        } else if instr & 0x9F00_0000 == 0x9000_0000 {
            let src = ((instr >> 29) & 3) | ((instr >> 3) & 0x001F_FFFC);
            if src.wrapping_add(0x0002_0000) & 0x001C_0000 == 0 {
                let pc = if encoding { pc >> 12 } else { 0u32.wrapping_sub(pc >> 12) };
                let dest = src.wrapping_add(pc);
                let mut v = instr & 0x9000_001F;
                v |= (dest & 3) << 29;
                v |= (dest & 0x0003_FFFC) << 3;
                v |= 0u32.wrapping_sub(dest & 0x0002_0000) & 0x00E0_0000;
                data[i..i + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        i += 4;
    }
    i
}

/// PowerPC "bl": opcode 18 with AA = 0, LK = 1, big-endian.
fn ppc(data: &mut [u8], ip: u32, encoding: bool) -> usize {
    let mut i = 0;
    while i + 4 <= data.len() {
        if data[i] >> 2 == 0x12 && data[i + 3] & 3 == 1 {
            let src = u32::from_be_bytes([data[i] & 3, data[i + 1], data[i + 2], data[i + 3] & !3]);
            let dest = rel(src, ip.wrapping_add(i as u32), encoding);
            data[i] = 0x48 | ((dest >> 24) & 3) as u8;
            data[i + 1] = (dest >> 16) as u8;
            data[i + 2] = (dest >> 8) as u8;
            data[i + 3] = (data[i + 3] & 3) | (dest as u8 & !3);
        }
        i += 4;
    }
    i
}

/// SPARC "call" with a displacement that fits 22 bits (sign-extended).
fn sparc(data: &mut [u8], ip: u32, encoding: bool) -> usize {
    let mut i = 0;
    while i + 4 <= data.len() {
        if (data[i] == 0x40 && data[i + 1] & 0xC0 == 0) || (data[i] == 0x7F && data[i + 1] & 0xC0 == 0xC0) {
            let src = u32::from_be_bytes(data[i..i + 4].try_into().unwrap()) << 2;
            let dest = rel(src, ip.wrapping_add(i as u32), encoding) >> 2;
            let dest = ((0u32.wrapping_sub((dest >> 22) & 1) << 22) & 0x3FFF_FFFF) | (dest & 0x3F_FFFF) | 0x4000_0000;
            data[i..i + 4].copy_from_slice(&dest.to_be_bytes());
        }
        i += 4;
    }
    i
}

/// Itanium: 16-byte bundles, whose template says which slots hold branches.
fn ia64(data: &mut [u8], ip: u32, encoding: bool) -> usize {
    const BRANCH_TABLE: [u32; 32] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 6, 6, 0, 0, 7, 7, 4, 4, 0, 0, 4, 4, 0, 0];
    let mut i = 0;
    while i + 16 <= data.len() {
        let mask = BRANCH_TABLE[(data[i] & 0x1F) as usize];
        for slot in 0..3 {
            if (mask >> slot) & 1 == 0 {
                continue;
            }
            let bit_pos = 5 + 41 * slot;
            let (byte_pos, bit_res) = (i + bit_pos / 8, bit_pos % 8);
            let mut instruction = 0u64;
            for j in 0..6 {
                instruction |= (data[byte_pos + j] as u64) << (8 * j);
            }
            let mut norm = instruction >> bit_res;
            if (norm >> 37) & 0xF == 0x5 && (norm >> 9) & 0x7 == 0 {
                let mut src = ((norm >> 13) & 0xF_FFFF) as u32;
                src |= (((norm >> 36) & 1) as u32) << 20;
                let dest = rel(src << 4, ip.wrapping_add(i as u32), encoding) >> 4;
                norm &= !(0x8F_FFFFu64 << 13);
                norm |= ((dest & 0xF_FFFF) as u64) << 13;
                norm |= ((dest & 0x10_0000) as u64) << (36 - 20);
                instruction &= (1u64 << bit_res) - 1;
                instruction |= norm << bit_res;
                for j in 0..6 {
                    data[byte_pos + j] = (instruction >> (8 * j)) as u8;
                }
            }
        }
        i += 16;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs a converter over `data` in pieces of the given sizes, as a stream would arrive.
    pub fn run(mut c: Converter, data: &[u8], pieces: &[usize]) -> Vec<u8> {
        let (mut out, mut pending) = (vec![], vec![]);
        let mut rest = data;
        for &p in pieces.iter().cycle() {
            if rest.is_empty() {
                break;
            }
            let (now, later) = rest.split_at(p.min(rest.len()));
            rest = later;
            pending.extend_from_slice(now);
            let n = c.convert(&mut pending);
            out.extend(pending.drain(..n));
        }
        out.extend(pending);
        out
    }

    fn all() -> Vec<Filter> {
        let mut v: Vec<Filter> = [Arch::X86, Arch::Arm, Arch::Armt, Arch::Arm64, Arch::Ppc, Arch::Sparc, Arch::Ia64]
            .into_iter()
            .map(|arch| Filter::Branch { arch, start: 0 })
            .collect();
        v.extend([Filter::Branch { arch: Arch::X86, start: 0x1000 }, Filter::Delta { distance: 1 }, Filter::Delta { distance: 7 }, Filter::Swap(2), Filter::Swap(4)]);
        v
    }

    /// Machine-code-like bytes: many E8/E9, 0xEB, 0xF0/0xF8, 0x48, 0x40 and 0x94 bytes.
    fn code() -> Vec<u8> {
        let mut x = 12345u32;
        (0..20000)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let r = (x >> 16) as u8;
                [0xE8, 0xE9, 0x0F, 0x85, 0xEB, 0xF0, 0xF8, 0x48, 0x40, 0x94, 0x90, 0x00, 0xFF, r, r, r][(x >> 8) as usize & 15]
            })
            .collect()
    }

    #[test]
    fn filters_round_trip_in_any_pieces() {
        let plain = code();
        for f in all() {
            let encoded = run(Converter::encoder(f), &plain, &[plain.len()]);
            assert_ne!(encoded, plain, "{f:?} changed nothing");
            for pieces in [&[plain.len()][..], &[1], &[3, 7, 1, 16], &[4096, 5]] {
                assert_eq!(run(Converter::decoder(f), &encoded, pieces), plain, "{f:?} {pieces:?}");
            }
        }
    }
}
