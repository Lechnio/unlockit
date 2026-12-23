use super::*;

/// Where the range decoder takes its bytes from. Past the end of the input
/// it gets zeros; the source remembers the overrun.
pub(crate) trait ByteIn {
    fn byte(&mut self) -> u8;
}

/// The state of the carryless range decoder of the original PPMd var.H (Ppmd7a in 7-Zip).
#[derive(Default, Clone, Copy)]
pub(crate) struct RangeState {
    range: u32,
    code: u32,
    low: u32,
}

impl RangeState {
    /// A fresh decoder: reads the 4 bytes of its initial code.
    pub(crate) fn init(inp: &mut impl ByteIn) -> Self {
        let code = (0..4).fold(0u32, |c, _| c << 8 | inp.byte() as u32);
        RangeState { range: 0xFFFF_FFFF, code, low: 0 }
    }
}

/// The range decoder at work: its state and its input.
pub(crate) struct RangeDecoder<'a, I: ByteIn> {
    pub(crate) st: &'a mut RangeState,
    pub(crate) inp: &'a mut I,
}

impl<I: ByteIn> RangeDecoder<'_, I> {
    #[inline(always)]
    fn normalize(&mut self) {
        let s = &mut *self.st;
        while s.low ^ s.low.wrapping_add(s.range) < K_TOP_VALUE
            || s.range < K_BOT_VALUE && {
                s.range = 0u32.wrapping_sub(s.low) & (K_BOT_VALUE - 1);
                true
            }
        {
            s.code = s.code << 8 | self.inp.byte() as u32;
            s.range <<= 8;
            s.low <<= 8;
        }
    }

    /// `None` if the range is too small for `total` (only in a damaged stream).
    #[inline(always)]
    fn get_threshold(&mut self, total: u32) -> Option<u32> {
        self.st.range /= total;
        (self.st.range != 0).then(|| self.st.code / self.st.range)
    }

    #[inline(always)]
    fn decode_bit_0(&mut self, size: u32) {
        self.st.range = size;
        self.normalize()
    }

    #[inline(always)]
    fn decode_bit_1(&mut self, size: u32) {
        let s = &mut *self.st;
        s.low = s.low.wrapping_add(size);
        s.code = s.code.wrapping_sub(size);
        s.range = (s.range & !(PPMD_BIN_SCALE - 1)).wrapping_sub(size);
    }

    #[inline(always)]
    fn decode(&mut self, start: u32, size: u32) {
        let s = &mut *self.st;
        let start = start.wrapping_mul(s.range);
        s.low = s.low.wrapping_add(start);
        s.code = s.code.wrapping_sub(start);
        s.range = s.range.wrapping_mul(size);
    }

    #[inline(always)]
    fn decode_final(&mut self, start: u32, freq: u32) {
        self.decode(start, freq);
        self.normalize()
    }
}

impl PPMd7 {
    /// The next symbol (0..=255), or `SYM_END` / `SYM_ERROR`.
    pub(crate) fn decode_symbol<I: ByteIn>(&mut self, rc: &mut RangeDecoder<I>) -> i32 {
        let mut char_mask: [u8; 256];

        let num_stats = self.mem.num_stats(self.min_context);
        if num_stats != 1 {
            let stats = self.mem.stats(self.min_context);
            let summ_freq = self.mem.summ_freq(self.min_context);

            let Some(mut count) = rc.get_threshold(summ_freq) else { return SYM_ERROR };
            let hi_cnt = count;

            let states = self.mem.states(stats, num_stats);
            let freq = states[1] as u32;
            count = count.wrapping_sub(freq);
            if (count as i32) < 0 {
                rc.decode_final(0, freq);
                self.found_state = stats;
                let sym = states[0];
                self.update1_0();
                return sym as i32;
            }

            self.prev_success = 0;

            let mut s = stats;
            let mut rest = &states[STATE_SIZE as usize..];
            while let [sym, freq, _, _, _, _, tail @ ..] = rest {
                s = s.next();
                let freq = *freq as u32;
                count = count.wrapping_sub(freq);
                if (count as i32) < 0 {
                    rc.decode_final(hi_cnt.wrapping_sub(count).wrapping_sub(freq), freq);
                    self.found_state = s;
                    let sym = *sym;
                    self.update1();
                    return sym as i32;
                }
                rest = tail;
            }

            if hi_cnt >= summ_freq {
                return SYM_ERROR;
            }

            let hi_cnt = hi_cnt.wrapping_sub(count);
            rc.decode(hi_cnt, summ_freq.wrapping_sub(hi_cnt));

            self.hi_bits_flag = Self::hi_bits_flag3(self.mem.symbol(self.found_state) as u32);
            char_mask = [u8::MAX; 256];

            self.mask_symbols(&mut char_mask, stats, num_stats);
        } else {
            let s = self.min_context.one_state();
            let range = rc.st.range;
            let code = rc.st.code;
            let prob = self.get_bin_summ();

            let mut pr: u32 = *prob as u32;
            let size0: u32 = (range >> 14) * pr;
            pr = ppmd_update_prob_1(pr);

            if code < size0 {
                *prob = (pr + (1 << PPMD_INT_BITS)) as u16;

                rc.decode_bit_0(size0);

                let sym = self.mem.symbol(s);
                self.update_bin(s);
                return sym as i32;
            }

            *prob = pr as u16;
            self.init_esc = self.exp_escape[(pr >> 10) as usize] as u32;

            rc.decode_bit_1(size0);

            char_mask = [u8::MAX; 256];
            char_mask[self.mem.symbol(s) as usize] = 0;
            self.prev_success = 0;
        }
        loop {
            rc.normalize();
            let mut mc = self.min_context;
            let num_masked = self.mem.num_stats(mc);

            while self.mem.num_stats(mc) == num_masked {
                self.order_fall += 1;
                if self.mem.suffix(mc).is_null() {
                    return SYM_END;
                }
                mc = self.mem.suffix(mc);
            }

            let stats = self.mem.stats(mc);
            let num_stats = self.mem.num_stats(mc);
            self.min_context = mc;

            let mut hi_cnt = 0;
            for state in self.mem.states(stats, num_stats).chunks_exact(STATE_SIZE as usize) {
                hi_cnt += (state[1] & char_mask[state[0] as usize]) as u32;
            }

            let mut freq_sum = 0;
            let see_source = self.make_esc_freq(num_masked, &mut freq_sum);
            freq_sum += hi_cnt;

            let Some(mut count) = rc.get_threshold(freq_sum) else { return SYM_ERROR };

            if count < hi_cnt {
                hi_cnt = count;
                let mut s = stats;
                let mut freq = 0;
                let mut rest = self.mem.states(stats, num_stats);
                while let [sym, f, _, _, _, _, tail @ ..] = rest {
                    freq = (f & char_mask[*sym as usize]) as u32;
                    count = count.wrapping_sub(freq);
                    if (count as i32) < 0 {
                        break;
                    }
                    s = s.next();
                    rest = tail;
                }

                rc.decode_final(hi_cnt.wrapping_sub(count).wrapping_sub(freq), freq);

                let see = self.get_see(see_source);
                see.update();

                self.found_state = s;
                let sym = self.mem.symbol(s);
                self.update2();
                return sym as i32;
            }

            if count >= freq_sum {
                return SYM_ERROR;
            }

            rc.decode(hi_cnt, freq_sum - hi_cnt);

            // We increase see.summ for sum of freqs of all non_masked symbols.
            // New see.summ value can overflow over 16-bits in some rare cases.
            let see = self.get_see(see_source);
            see.summ = see.summ.wrapping_add(freq_sum as u16);

            self.mask_symbols(&mut char_mask, stats, num_stats);
        }
    }
}
