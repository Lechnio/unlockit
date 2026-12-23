// Author: Lechnio (https://github.com/Lechnio)
//! BCJ2, 7-Zip's x86 filter for executables at high compression levels. It
//! splits the code into four streams: the main stream with the addresses of
//! CALL (E8) and JMP/Jcc (E9, 0F 8x) removed, the CALL addresses, the jump
//! addresses (both absolute, big-endian) and a range-coded stream of one bit
//! per such opcode: was its address moved out or not. Follows Bcj2.c of the
//! LZMA SDK (9.20), whose streams 7-Zip still writes.

use std::io;

/// The input streams after the main one: CALL addresses, jump addresses and the
/// range coder. `get` hands out the next `n` bytes of one.
pub trait Sides {
    fn get(&mut self, stream: usize, n: usize) -> io::Result<&[u8]>;
}

pub const CALL: usize = 0;
pub const JUMP: usize = 1;
pub const RC: usize = 2;

const TOP: u32 = 1 << 24;
const MODEL_BITS: u32 = 11;
const MOVE_BITS: u32 = 5;

pub struct Decoder<S: Sides> {
    pub sides: S,
    probs: [u16; 258],
    range: u32,
    code: u32,
    started: bool,
    prev: u8,
    /// Output bytes so far, and the most there may be.
    pos: u64,
    size: u64,
}

impl<S: Sides> Decoder<S> {
    pub fn new(sides: S, size: u64) -> Self {
        Decoder { sides, probs: [1 << (MODEL_BITS - 1); 258], range: 0, code: 0, started: false, prev: 0, pos: 0, size }
    }

    fn rc_byte(&mut self) -> io::Result<u32> {
        Ok(self.sides.get(RC, 1)?[0] as u32)
    }

    fn bit(&mut self, i: usize) -> io::Result<bool> {
        if !self.started {
            self.started = true;
            self.range = u32::MAX;
            for _ in 0..5 {
                self.code = (self.code << 8) | self.rc_byte()?;
            }
        }
        let p = self.probs[i] as u32;
        let bound = (self.range >> MODEL_BITS) * p;
        let bit = if self.code < bound {
            self.range = bound;
            self.probs[i] = (p + (((1 << MODEL_BITS) - p) >> MOVE_BITS)) as u16;
            false
        } else {
            self.range -= bound;
            self.code -= bound;
            self.probs[i] = (p - (p >> MOVE_BITS)) as u16;
            true
        };
        if self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.rc_byte()?;
        }
        Ok(bit)
    }

    /// Decodes the main-stream bytes `main`, appending the output to `out`.
    pub fn decode(&mut self, main: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        for &b in main {
            if self.pos == self.size {
                return Ok(());
            }
            out.push(b);
            self.pos += 1;
            let jump = b & 0xFE == 0xE8 || (self.prev == 0x0F && b & 0xF0 == 0x80);
            if !jump || self.pos == self.size {
                self.prev = b;
                continue;
            }
            let prob = match b {
                0xE8 => self.prev as usize,
                0xE9 => 256,
                _ => 257,
            };
            if !self.bit(prob)? {
                self.prev = b;
                continue;
            }
            let from = if b == 0xE8 { CALL } else { JUMP };
            let abs = u32::from_be_bytes(self.sides.get(from, 4)?.try_into().unwrap());
            let dest = abs.wrapping_sub((self.pos as u32).wrapping_add(4));
            for byte in dest.to_le_bytes() {
                if self.pos == self.size {
                    break;
                }
                out.push(byte);
                self.pos += 1;
            }
            self.prev = (dest >> 24) as u8;
        }
        Ok(())
    }
}
