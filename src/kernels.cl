// Author: Lechnio (https://github.com/Lechnio)
// GPU kernels: mask candidate generation + PBKDF2 for RAR5 and ZIP-AES,
// the SHA-1 / SHA-256 key derivations of RAR 3.x and 7-Zip, and key schedule
// + deflate / CRC filters for ZipCrypto.
// Each work-item tests the password with index (base + global_id).
//
// Written in OpenCL C through the macros of kernel_prelude.h, which is put in
// front of this file: the same source is built by the OpenCL driver at run
// time and as CUDA (NVRTC, at build time).
//
// All hashing works on big-endian 32-bit words. Every PBKDF2 iteration hashes
// one previous digest, so the padding words are compile-time constants and the
// fully unrolled rounds let the compiler drop their share of the work.

// HIT_CAP, KDF_MAX_PW and SEVENZIP_MAX_SALT come from the host (gpu/limits.rs).
#define KEY_WORDS 16

// result[0] = hit counter, result[1..] = ids (gid) to confirm on the CPU.
INLINE void emit_hit(GLOBAL_AS u32* result, u32 gid) {
    u32 slot = ATOMIC_INC(&result[0]);
    if (slot < HIT_CAP) result[slot + 1] = gid;
}

// The parameters every mask kernel starts with. A work-item's candidate index
// is a number in base cs_len, cut into pieces of `piece` digits that each fit
// in a u64 (see Start in gpu/queue.rs): base + the work-item id, then
// base_mid, then base_hi. Only lengths with more than 2^64 items use the
// last two; the index is read once per work-item, so they cost nothing.
#define MASK_PARAMS CONSTANT_AS u8* cs, u32 cs_len, u32 plen, u64 base, u64 base_mid, u64 base_hi, u32 piece, u64 n
#define MASK_DIGITS(gid) digits_at(base + (gid), base_mid, base_hi, piece, cs_len)

typedef struct { u64 idx, mid, hi; u32 left, piece, cs_len; } Digits;

INLINE Digits digits_at(u64 lo, u64 mid, u64 hi, u32 piece, u32 cs_len) {
    Digits d = {lo, mid, hi, piece, piece, cs_len};
    return d;
}

// The next digit of the index, least significant (the last character) first.
INLINE u32 next_digit(Digits* d) {
    u32 r = (u32)(d->idx % d->cs_len);
    d->idx /= d->cs_len;
    if (--d->left == 0) { d->idx = d->mid; d->mid = d->hi; d->left = d->piece; }
    return r;
}

// The password of length plen at index d as big-endian words, zero-padded to
// one HMAC key block.
INLINE void candidate_words(Digits d, CONSTANT_AS u8* cs, u32 plen, u32* key) {
    for (int i = 0; i < KEY_WORDS; i++) key[i] = 0;
    for (int i = (int)plen - 1; i >= 0; i--) key[i >> 2] |= (u32)cs[next_digit(&d)] << (24 - ((i & 3) << 3));
}

#define CH(x, y, z)  CHOOSE32((x), (y), (z))
#define MAJ(x, y, z) MAJORITY32((x), (y), (z))
#define ROTL(x, n)   ROTL32((u32)(x), (u32)(n))

// ================================================================= SHA-256
CONSTANT_TABLE u32 K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

#define BSIG0(x) (ROTL(x,30) ^ ROTL(x,19) ^ ROTL(x,10))
#define BSIG1(x) (ROTL(x,26) ^ ROTL(x,21) ^ ROTL(x,7))
#define SSIG0(x) (ROTL(x,25) ^ ROTL(x,14) ^ ((x) >> 3))
#define SSIG1(x) (ROTL(x,15) ^ ROTL(x,13) ^ ((x) >> 10))

INLINE void sha256_init(u32* st) {
    st[0]=0x6a09e667; st[1]=0xbb67ae85; st[2]=0x3c6ef372; st[3]=0xa54ff53a;
    st[4]=0x510e527f; st[5]=0x9b05688c; st[6]=0x1f83d9ab; st[7]=0x5be0cd19;
}

// Compresses one block; w[16] is used as the rolling message schedule and is clobbered.
INLINE void sha256_block(u32* st, u32* w) {
    u32 a=st[0], b=st[1], c=st[2], d=st[3], e=st[4], f=st[5], g=st[6], h=st[7];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        if (i >= 16)
            w[i & 15] += SSIG1(w[(i - 2) & 15]) + w[(i - 7) & 15] + SSIG0(w[(i - 15) & 15]);
        // a share of the additions on the FMA pipe, which the ALU-bound rounds leave idle
        u32 t1 = ADD_FMA(h, BSIG1(e) + CH(e, f, g) + K256[i] + w[i & 15]);
        u32 t2 = ADD_FMA(BSIG0(a), MAJ(a, b, c));
        h = g; g = f; f = e; e = ADD_FMA(d, t1); d = c; c = b; b = a; a = ADD_FMA(t1, t2);
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

INLINE void hmac256_pads(const u32* key, u32* ip, u32* op) {
    u32 w[16];
    for (int i = 0; i < 16; i++) w[i] = key[i] ^ 0x36363636;
    sha256_init(ip); sha256_block(ip, w);
    for (int i = 0; i < 16; i++) w[i] = key[i] ^ 0x5c5c5c5c;
    sha256_init(op); sha256_block(op, w);
}

// Outer HMAC hash over the 32-byte inner digest; the result goes to out.
INLINE void hmac256_outer(const u32* op, const u32* inner, u32* out) {
    u32 w[16];
    for (int i = 0; i < 8; i++) { w[i] = inner[i]; out[i] = op[i]; }
    w[8] = 0x80000000;
    for (int i = 9; i < 15; i++) w[i] = 0;
    w[15] = (64 + 32) * 8;
    sha256_block(out, w);
}

// u = HMAC(u): one PBKDF2 iteration.
INLINE void hmac256_iterate(const u32* ip, const u32* op, u32* u) {
    u32 w[16], st[8];
    for (int i = 0; i < 8; i++) { w[i] = u[i]; st[i] = ip[i]; }
    w[8] = 0x80000000;
    for (int i = 9; i < 15; i++) w[i] = 0;
    w[15] = (64 + 32) * 8;
    sha256_block(st, w);
    hmac256_outer(op, st, u);
}

KERNEL void rar5(MASK_PARAMS, u32 iters, CONSTANT_AS u32* salt, u32 check_even, u32 check_odd,
                   GLOBAL_AS u32* result) {
    u64 gid = GID();
    if (gid >= n) return;
    u32 key[KEY_WORDS], ip[8], op[8];
    candidate_words(MASK_DIGITS(gid), cs, plen, key);
    hmac256_pads(key, ip, op);

    // U1 = HMAC(salt || 00 00 00 01): 16 + 4 bytes, padded to one block
    u32 w[16], st[8], u[8], t[8];
    for (int i = 0; i < 4; i++) w[i] = salt[i];
    w[4] = 1;
    w[5] = 0x80000000;
    for (int i = 6; i < 15; i++) w[i] = 0;
    w[15] = (64 + 20) * 8;
    for (int i = 0; i < 8; i++) st[i] = ip[i];
    sha256_block(st, w);
    hmac256_outer(op, st, u);

    for (int i = 0; i < 8; i++) t[i] = u[i];
    for (u32 it = 1; it < iters; it++) {
        hmac256_iterate(ip, op, u);
        for (int i = 0; i < 8; i++) t[i] ^= u[i];
    }
    if ((t[0] ^ t[2] ^ t[4] ^ t[6]) == check_even && (t[1] ^ t[3] ^ t[5] ^ t[7]) == check_odd)
        emit_hit(result, (u32)gid);
}

// ================================================================= SHA-1
// The 5-term sum of a round, one of its additions on the FMA pipe (see ADD_FMA).
#define SHA1_SUM(r, f, e, k, w) ADD_FMA((r) + (f), (e) + (k) + (w))

INLINE void sha1_init(u32* st) {
    st[0]=0x67452301; st[1]=0xEFCDAB89; st[2]=0x98BADCFE; st[3]=0x10325476; st[4]=0xC3D2E1F0;
}

INLINE void sha1_block(u32* st, u32* w) {
    u32 a=st[0], b=st[1], c=st[2], d=st[3], e=st[4];
    #pragma unroll
    for (int i = 0; i < 80; i++) {
        if (i >= 16)
            w[i & 15] = ROTL(w[(i - 3) & 15] ^ w[(i - 8) & 15] ^ w[(i - 14) & 15] ^ w[i & 15], 1);
        u32 f, k;
        if (i < 20)      { f = CH(b, c, d);  k = 0x5a827999; }
        else if (i < 40) { f = b ^ c ^ d;    k = 0x6ed9eba1; }
        else if (i < 60) { f = MAJ(b, c, d); k = 0x8f1bbcdc; }
        else             { f = b ^ c ^ d;    k = 0xca62c1d6; }
        u32 t = SHA1_SUM(ROTL(a, 5), f, e, k, w[i & 15]);
        e = d; d = c; c = ROTL(b, 30); b = a; a = t;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e;
}

INLINE void hmac1_pads(const u32* key, u32* ip, u32* op) {
    u32 w[16];
    for (int i = 0; i < 16; i++) w[i] = key[i] ^ 0x36363636;
    sha1_init(ip); sha1_block(ip, w);
    for (int i = 0; i < 16; i++) w[i] = key[i] ^ 0x5c5c5c5c;
    sha1_init(op); sha1_block(op, w);
}

// SHA-1 of a 20-byte message that follows one 64-byte block (an HMAC pad).
// The full 80-word schedule with its constant words lets the compiler fold
// them away; a rolling 16-word schedule hides most of them. ~9% faster.
#define S1R(f, k, wv) { u32 t_ = SHA1_SUM(ROTL(a,5), (f), e, (k), (wv)); e = d; d = c; c = ROTL(b,30); b = a; a = t_; }
INLINE void sha1_20(const u32* init, const u32* m, u32* out) {
    u32 a=init[0], b=init[1], c=init[2], d=init[3], e=init[4];
    u32 W[80];
    W[0]=m[0]; W[1]=m[1]; W[2]=m[2]; W[3]=m[3]; W[4]=m[4];
    W[5]=0x80000000; for (int i = 6; i < 15; i++) W[i] = 0; W[15] = (64 + 20) * 8;
    #pragma unroll
    for (int i = 16; i < 80; i++) W[i] = ROTL(W[i-3] ^ W[i-8] ^ W[i-14] ^ W[i-16], 1);
    #pragma unroll
    for (int i = 0; i < 20; i++) S1R(CH(b,c,d), 0x5a827999, W[i]);
    #pragma unroll
    for (int i = 20; i < 40; i++) S1R(b^c^d, 0x6ed9eba1, W[i]);
    #pragma unroll
    for (int i = 40; i < 60; i++) S1R(MAJ(b,c,d), 0x8f1bbcdc, W[i]);
    #pragma unroll
    for (int i = 60; i < 80; i++) S1R(b^c^d, 0xca62c1d6, W[i]);
    out[0]=init[0]+a; out[1]=init[1]+b; out[2]=init[2]+c; out[3]=init[3]+d; out[4]=init[4]+e;
}

INLINE void hmac1_outer(const u32* op, const u32* inner, u32* out) { sha1_20(op, inner, out); }

INLINE void hmac1_iterate(const u32* ip, const u32* op, u32* u) {
    u32 st[5];
    sha1_20(ip, u, st);
    sha1_20(op, st, u);
}

// ZIP-AES prefilter: only the PBKDF2 block holding the 2-byte verifier, which
// is the high half of word `verifier_word` of that block.
KERNEL void zipaes(MASK_PARAMS, CONSTANT_AS u32* salt, u32 salt_words, u32 block_index,
                     u32 verifier_word, u32 verifier,
                     GLOBAL_AS u32* result) {
    u64 gid = GID();
    if (gid >= n) return;
    u32 key[KEY_WORDS], ip[5], op[5];
    candidate_words(MASK_DIGITS(gid), cs, plen, key);
    hmac1_pads(key, ip, op);

    // U1 = HMAC(salt || be32(block_index))
    u32 w[16], st[5], u[5], t[5];
    for (int i = 0; i < 16; i++) w[i] = 0;
    for (u32 i = 0; i < salt_words; i++) w[i] = salt[i];
    w[salt_words] = block_index;
    w[salt_words + 1] = 0x80000000;
    w[15] = (64 + salt_words * 4 + 4) * 8;
    for (int i = 0; i < 5; i++) st[i] = ip[i];
    sha1_block(st, w);
    hmac1_outer(op, st, u);

    for (int i = 0; i < 5; i++) t[i] = u[i];
    for (u32 it = 1; it < 1000; it++) {
        hmac1_iterate(ip, op, u);
        for (int i = 0; i < 5; i++) t[i] ^= u[i];
    }
    u32 word = t[0];
    for (u32 i = 1; i < 5; i++) if (i == verifier_word) word = t[i];
    if ((word >> 16) == verifier) emit_hit(result, (u32)gid);
}

// ================================================================= RAR 3.x
// SHA-1 over 2^18 repetitions of password (UTF-16LE) || salt || 24-bit counter;
// every 2^14-th intermediate digest gives one IV byte. The kernel only derives
// key and IV (8 words per candidate); the cheap AES/CRC test runs on the CPU.

// The hashed stream is chunk, chunk, ... with chunk = password || salt ||
// counter, c = 2*plen + 11 bytes. 64 chunks always fill exactly c blocks (a
// "pass"), so the stream is built straight into block words: the 4 bytes at
// chunk offset q are the precomputed word W[q] (counter bytes left zero), and
// the counter is or-ed in only for the words that overlap it.

#define RAR3_ROUNDS 0x40000u
#define RAR3_MAX_CHUNK (2 * KDF_MAX_PW + 11)
#define RAR3_MAX_GROUP 256

// W[q] for this work-item; stored column-wise in local memory (no bank conflicts).
#define W_AT(q) W[(q) * LSIZE() + LID()]

// The 4 stream bytes at chunk offset q of chunk number `chunk`. The counter's
// 3 bytes read as bswap(chunk) (chunk < 2^24), shifted to where they start
// relative to the word.
INLINE u32 rar3_word(LOCAL_AS const u32* W, u32 q, u32 c, u32 chunk) {
    u32 word = W_AT(q);
    int d = (int)(c - 3) - (int)q;
    if (d > -3 && d < 4) {
        u32 be = BSWAP32(chunk);
        word |= d >= 0 ? be >> (8 * d) : be << (-8 * d);
    }
    return word;
}

KERNEL_GROUP(RAR3_MAX_GROUP)
void rar3(MASK_PARAMS, CONSTANT_AS u8* salt, GLOBAL_AS u32* out) {
    SHARED u32 W[RAR3_MAX_CHUNK * RAR3_MAX_GROUP];
    u64 gid = GID();
    if (gid >= n) return;

    // chunk template t[] (password as UTF-16LE, salt, zeroed counter) -> W[q]
    u8 t[RAR3_MAX_CHUNK];
    u32 c = 2 * plen + 11;
    Digits d = MASK_DIGITS(gid);
    for (int i = (int)plen - 1; i >= 0; i--) { t[2 * i] = cs[next_digit(&d)]; t[2 * i + 1] = 0; }
    for (u32 i = 0; i < 8; i++) t[2 * plen + i] = salt[i];
    t[c - 3] = t[c - 2] = t[c - 1] = 0;
    for (u32 q = 0, q1 = 1 % c, q2 = 2 % c, q3 = 3 % c; q < c; q++) {
        W_AT(q) = (u32)t[q] << 24 | (u32)t[q1] << 16 | (u32)t[q2] << 8 | t[q3];
        q1 = q1 + 1 == c ? 0 : q1 + 1; q2 = q2 + 1 == c ? 0 : q2 + 1; q3 = q3 + 1 == c ? 0 : q3 + 1;
    }

    u32 st[5], x[16], iv[4] = {0, 0, 0, 0};
    sha1_init(st);
    u32 q = 0, chunk = 0;
    for (u32 pass = 0; pass < RAR3_ROUNDS / 64; pass++) {
        if (pass % 256 == 0) {
            // IV byte: the digest right after the first chunk of this pass
            u32 s2[5] = {st[0], st[1], st[2], st[3], st[4]};
            for (int i = 0; i < 16; i++) x[i] = 0;
            for (u32 r = 0; r < c; r++) {
                u32 byte = r < c - 3 ? t[r] : (chunk >> (8 * (r - (c - 3)))) & 0xff;
                x[r >> 2] |= byte << (24 - 8 * (r & 3));
            }
            x[c >> 2] |= 0x80u << (24 - 8 * (c & 3));
            x[15] = (chunk + 1) * c * 8;
            sha1_block(s2, x);
            u32 b = pass / 256;
            iv[b >> 2] |= (s2[4] & 0xff) << (8 * (b & 3));
        }
        for (u32 blk = 0; blk < c; blk++) {
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                x[k] = rar3_word(W, q, c, chunk);
                q += 4;
                if (q >= c) { q -= c; chunk++; }
            }
            sha1_block(st, x);
        }
    }
    // the stream is a whole number of blocks: the padding block is constant
    for (int i = 0; i < 16; i++) x[i] = 0;
    x[0] = 0x80000000u;
    x[15] = c << 21;
    sha1_block(st, x);

    GLOBAL_AS u32* o = out + gid * 8;
    for (int i = 0; i < 4; i++) { o[i] = st[i]; o[4 + i] = iv[i]; }
}

// ================================================================= 7-Zip
// SHA-256 over 2^cycles repetitions of salt || password (UTF-16LE) || 64-bit
// counter, built from word templates as in the RAR 3.x kernel. Outputs the
// 8-word key; AES and the CRC are checked on the CPU.

#define SZ_MAX_CHUNK (SEVENZIP_MAX_SALT + 2 * KDF_MAX_PW + 8)
#define SZ_GROUP 128

// The 4 stream bytes at chunk offset q of chunk number `chunk`. The template
// has the counter's bytes zeroed; only its low 4 bytes can be non-zero (at most
// 2^30 chunks), and as stream bytes they read as bswap(chunk), shifted to
// where the counter starts relative to the word.
INLINE u32 sz_word(LOCAL_AS const u32* W, u32 q, u32 c, u64 chunk) {
    u32 word = W_AT(q);
    int d = (int)(c - 8) - (int)q;
    if (d > -4 && d < 4) {
        u32 be = BSWAP32((u32)chunk);
        word |= d >= 0 ? be >> (8 * d) : be << (-8 * d);
    }
    return word;
}

KERNEL_GROUP(SZ_GROUP)
void sevenzip(MASK_PARAMS, CONSTANT_AS u8* salt, u32 salt_len, u32 cycles, GLOBAL_AS u32* out) {
    SHARED u32 W[SZ_MAX_CHUNK * SZ_GROUP];
    u64 gid = GID();
    if (gid >= n) return;

    u8 t[SZ_MAX_CHUNK];
    u32 c = salt_len + 2 * plen + 8;
    for (u32 i = 0; i < salt_len; i++) t[i] = salt[i];
    Digits d = MASK_DIGITS(gid);
    for (int i = (int)plen - 1; i >= 0; i--) {
        t[salt_len + 2 * i] = cs[next_digit(&d)];
        t[salt_len + 2 * i + 1] = 0;
    }
    for (u32 i = c - 8; i < c; i++) t[i] = 0;
    for (u32 q = 0, q1 = 1 % c, q2 = 2 % c, q3 = 3 % c; q < c; q++) {
        W_AT(q) = (u32)t[q] << 24 | (u32)t[q1] << 16 | (u32)t[q2] << 8 | t[q3];
        q1 = q1 + 1 == c ? 0 : q1 + 1; q2 = q2 + 1 == c ? 0 : q2 + 1; q3 = q3 + 1 == c ? 0 : q3 + 1;
    }

    u32 st[8], x[16];
    sha256_init(st);
    u32 q = 0;
    u64 chunk = 0;
    u32 passes = 1u << (cycles - 6);   // 64 chunks fill exactly c blocks
    for (u32 pass = 0; pass < passes; pass++) {
        for (u32 blk = 0; blk < c; blk++) {
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                x[k] = sz_word(W, q, c, chunk);
                q += 4;
                if (q >= c) { q -= c; chunk++; }
            }
            sha256_block(st, x);
        }
    }
    // the stream is a whole number of blocks: the padding block is constant
    u64 bits = ((u64)c << cycles) * 8;
    for (int i = 0; i < 16; i++) x[i] = 0;
    x[0] = 0x80000000u;
    x[14] = (u32)(bits >> 32);
    x[15] = (u32)bits;
    sha256_block(st, x);

    GLOBAL_AS u32* o = out + gid * 8;
    for (int i = 0; i < 8; i++) o[i] = st[i];
}

// ================================================================= ZipCrypto

#define ZC_HEADER 12
#define ZC_PROBE 32

// The CRC table lookups conflict in shared memory banks (random indices, about
// 2.6 accesses per bank on average), but copies of the table per lane cost
// more than they save: 16 or 32 copies measured 5-30% slower (fewer groups
// per SM, extra address arithmetic).
INLINE void zc_update(u32* k, u32 c, LOCAL_AS const u32* crc) {
    k[0] = crc[(k[0] ^ c) & 0xff] ^ (k[0] >> 8);
    k[1] = (k[1] + (k[0] & 0xff)) * 134775813u + 1u;
    k[2] = crc[(k[2] ^ (k[1] >> 24)) & 0xff] ^ (k[2] >> 8);
}

INLINE u32 zc_dec(u32* k, u32 c, LOCAL_AS const u32* crc) {
    u32 t = (k[2] | 2) & 0xffff;
    u32 p = (c ^ (t * (t ^ 1) >> 8)) & 0xff;
    zc_update(k, p, crc);
    return p;
}

// Same filter as deflate_plausible() in check.rs: does the start of the
// decrypted stream look like valid deflate. Running out of input = plausible.
// The stream is decrypted as it is read, into a bit buffer in a register: a
// decrypted copy would be an array in local memory, which the profile showed
// as a third of the kernel's L1 traffic, each byte its own 32-byte sector.

CONSTANT_TABLE u16 LBASE[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
CONSTANT_TABLE u8  LEXT[29]  = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
CONSTANT_TABLE u16 DBASE[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
CONSTANT_TABLE u8  DEXT[30]  = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};

// The first `end` bytes of the test file, decrypted with keys k as read.
typedef struct {
    u32 k[3], buf, nbits, pos, end;
    int eof;
    GLOBAL_AS const u8* body;
    LOCAL_AS const u32* crc;
} bits_t;

// n bits (at most 24), least significant first; past the end sets eof.
INLINE u32 bits_lsb(bits_t* s, u32 n) {
    while (s->nbits < n) {
        if (s->pos == s->end) { s->eof = 1; return 0; }
        s->buf |= zc_dec(s->k, s->body[s->pos++], s->crc) << s->nbits;
        s->nbits += 8;
    }
    u32 v = s->buf & ((1u << n) - 1);
    s->buf >>= n;
    s->nbits -= n;
    return v;
}

// n bits, most significant first (Huffman codes)
INLINE u32 bits_msb(bits_t* s, u32 n) {
    u32 v = 0;
    for (u32 q = 0; q < n; q++) v = (v << 1) | bits_lsb(s, 1);
    return v;
}

// d64: Deflate64 (length code 285 = 3 + 16 extra bits, distance codes 30 and 31)
INLINE int deflate_ok(bits_t* s, u64 unp, u32 d64) {
    u32 is_final = bits_lsb(s, 1);
    u32 type = bits_lsb(s, 2);
    if (s->eof) return 1;
    if (type == 0) {
        // stored block: LEN and its complement NLEN from the next byte on
        bits_lsb(s, 5);
        u32 stored_len = bits_lsb(s, 16), stored_nlen = bits_lsb(s, 16);
        if (s->eof) return 1;
        return stored_len == (~stored_nlen & 0xffff) && !(is_final && stored_len != unp);
    }
    if (type == 3) return 0;
    if (type == 2) {
        u32 hlit = bits_lsb(s, 5), hdist = bits_lsb(s, 5), hclen = bits_lsb(s, 4);
        if (s->eof) return 1;
        if (hlit > 29 || (hdist > 29 && !d64)) return 0;
        u32 kraft = 0;
        for (u32 i = 0; i < hclen + 4; i++) {
            u32 l = bits_lsb(s, 3);
            if (s->eof) return 1;
            if (l) kraft += 128 >> l;
        }
        return kraft == 128;
    }
    u64 out = 0;
    for (;;) {
        u32 code = bits_msb(s, 7), sym;
        if (s->eof) return 1;
        if (code <= 0x17) {
            sym = 256 + code;
        } else {
            code = (code << 1) | bits_lsb(s, 1);
            if (code >= 0x30 && code <= 0xBF)      sym = code - 0x30;
            else if (code >= 0xC0 && code <= 0xC7) sym = 280 + code - 0xC0;
            else { code = (code << 1) | bits_lsb(s, 1); sym = 144 + code - 0x190; }
            if (s->eof) return 1;
        }
        if (sym < 256) {
            out++;
        } else if (sym == 256) {
            return !(is_final && out != unp);
        } else if (sym > 285) {
            return 0;
        } else {
            u32 li = sym - 257;
            u32 length = (li == 28 && d64) ? 3 + bits_lsb(s, 16) : LBASE[li] + bits_lsb(s, LEXT[li]);
            u32 dc = bits_msb(s, 5);
            if (s->eof) return 1;
            if (dc >= 30 && !d64) return 0;
            u32 dist = dc >= 30 ? 32769 + (dc - 30) * 16384 + bits_lsb(s, 14) : DBASE[dc] + bits_lsb(s, DEXT[dc]);
            if (s->eof) return 1;
            if (dist > out) return 0;
            out += length;
        }
        if (out > unp) return 0;
    }
}

// One work-item = one password prefix (plen-1 characters, index base+item;
// a thread takes one item, or ZC_STORED_PREFIXES in the stored kernel); it
// derives the prefix keys once and tries every last character. A hit id is
// item * cs_len + (last character index).
// headers: 12 encrypted header bytes per file (file 0 = the test file);
// body: the test file's encrypted data after its header.

INLINE void zc_load_table(CONSTANT_AS u32* table, LOCAL_AS u32* crc) {
    for (u32 i = LID(); i < 256; i += LSIZE()) crc[i] = table[i];
    BARRIER();
}

// Keys after the password prefix at index d.
INLINE void zc_prefix_keys(CONSTANT_AS u8* cs, u32 plen, Digits d, LOCAL_AS const u32* crc, u32* pk) {
    u8 prefix[64];
    for (int i = (int)plen - 2; i >= 0; i--) prefix[i] = cs[next_digit(&d)];
    pk[0] = 0x12345678; pk[1] = 0x23456789; pk[2] = 0x34567890;
    for (u32 i = 0; i + 1 < plen; i++) zc_update(pk, prefix[i], crc);
}

// Do all check bytes match for the password ending in `last_char`; test = the
// keys after the test file's header.
INLINE int zc_headers_ok(const u32* pk, u32 last_char, CONSTANT_AS u8* headers, CONSTANT_AS u8* checks,
                         u32 nfiles, LOCAL_AS const u32* crc, u32* test) {
    u32 k[3] = {pk[0], pk[1], pk[2]};
    zc_update(k, last_char, crc);
    for (u32 f = 0; f < nfiles; f++) {
        u32 kk[3] = {k[0], k[1], k[2]}, last = 0;
        for (int i = 0; i < ZC_HEADER; i++) last = zc_dec(kk, headers[f * ZC_HEADER + i], crc);
        if (last != checks[f]) return 0;
        if (f == 0) { test[0] = kk[0]; test[1] = kk[1]; test[2] = kk[2]; }
    }
    return 1;
}

// Deflated test file: the start of the decrypted stream must look like deflate.
KERNEL void zipcrypto_deflate(MASK_PARAMS, CONSTANT_AS u8* headers, CONSTANT_AS u8* checks, u32 nfiles,
                                GLOBAL_AS const u8* body, u32 body_len, u32 crc32, u64 unp,
                                CONSTANT_AS u8* known, u32 known_len, u32 d64,
                                CONSTANT_AS u32* crc_table, GLOBAL_AS u32* result) {
    SHARED u32 crc[256];
    zc_load_table(crc_table, crc);
    u64 gid = GID();
    if (gid >= n) return;
    u32 pk[3], test[3];
    zc_prefix_keys(cs, plen, MASK_DIGITS(gid), crc, pk);
    u32 probe_len = UMIN(body_len, (u32)ZC_PROBE);
    for (u32 d = 0; d < cs_len; d++) {
        if (!zc_headers_ok(pk, cs[d], headers, checks, nfiles, crc, test)) continue;
        bits_t s = {{test[0], test[1], test[2]}, 0, 0, 0, probe_len, 0, body, crc};
        if (deflate_ok(&s, unp, d64)) emit_hit(result, (u32)(gid * cs_len + d));
    }
}

// Test file of another method (BZip2, LZMA, XZ, Zstandard, PPMd, ...): the
// known bits at the start of its stream, a (value, mask) pair per byte; the
// CPU unpacks what passes.
KERNEL void zipcrypto_probe(MASK_PARAMS, CONSTANT_AS u8* headers, CONSTANT_AS u8* checks, u32 nfiles,
                              CONSTANT_AS u8* body, CONSTANT_AS u8* probe, u32 probe_len,
                              CONSTANT_AS u32* crc_table, GLOBAL_AS u32* result) {
    SHARED u32 crc[256];
    zc_load_table(crc_table, crc);
    u64 gid = GID();
    if (gid >= n) return;
    u32 pk[3], test[3];
    zc_prefix_keys(cs, plen, MASK_DIGITS(gid), crc, pk);
    for (u32 d = 0; d < cs_len; d++) {
        if (!zc_headers_ok(pk, cs[d], headers, checks, nfiles, crc, test)) continue;
        u32 i = 0;
        while (i < probe_len && (zc_dec(test, body[i], crc) & probe[2 * i + 1]) == probe[2 * i]) i++;
        if (i == probe_len) emit_hit(result, (u32)(gid * cs_len + d));
    }
}

// Stored test file: only its CRC over the whole data can confirm a password.
// That loop is long and only 1 candidate in 256 needs it, so instead of
// running it where it is found (stalling the other 31 threads of the warp),
// candidates are queued per work-group and checked one per thread. A
// work-item tries ZC_STORED_PREFIXES password prefixes, and after each one the
// group checks whole rounds of the queue (every thread busy), keeping the rest
// for later: the profile showed a group's lone checking warp holding back
// the whole group, with 7 of its 8 warps done.
#define ZC_QUEUE 1024

// Checks the queued candidates: all of them when `all`, otherwise only whole
// rounds of one per thread, moving the rest to the front. Every thread of the
// group calls it, after a barrier.
INLINE void zc_check_queue(LOCAL_AS u32* queue_keys, LOCAL_AS u32* queue_ids, LOCAL_AS u32* queued, int all,
                           GLOBAL_AS const u8* body, u32 body_len, u32 crc32, LOCAL_AS const u32* crc,
                           GLOBAL_AS u32* result) {
    u32 count = UMIN(*queued, (u32)ZC_QUEUE);
    u32 checked = all ? count : count / LSIZE() * LSIZE();
    if (!all) {
        BARRIER();   // everyone has read `queued` before it changes
        if (checked == 0) return;
    }
    for (u32 e = LID(); e < checked; e += LSIZE()) {
        u32 k[3] = {queue_keys[3 * e], queue_keys[3 * e + 1], queue_keys[3 * e + 2]}, r = 0xffffffffu;
        for (u32 i = 0; i < body_len; i++) {
            u32 p = zc_dec(k, body[i], crc);
            r = crc[(r ^ p) & 0xff] ^ (r >> 8);
        }
        if (~r == crc32) emit_hit(result, queue_ids[e]);
    }
    if (all) return;
    BARRIER();
    // fewer than LSIZE() remain, all of them past index LSIZE(): no overlap
    u32 rest = count - checked, e = LID();
    if (e < rest) {
        queue_keys[3 * e] = queue_keys[3 * (checked + e)];
        queue_keys[3 * e + 1] = queue_keys[3 * (checked + e) + 1];
        queue_keys[3 * e + 2] = queue_keys[3 * (checked + e) + 2];
        queue_ids[e] = queue_ids[checked + e];
    }
    if (e == 0) *queued = rest;
    BARRIER();
}

KERNEL void zipcrypto_stored(MASK_PARAMS, CONSTANT_AS u8* headers, CONSTANT_AS u8* checks, u32 nfiles,
                               GLOBAL_AS const u8* body, u32 body_len, u32 crc32, u64 unp,
                               CONSTANT_AS u8* known, u32 known_len, u32 d64_unused,
                               CONSTANT_AS u32* crc_table, GLOBAL_AS u32* result) {
    SHARED u32 crc[256];
    SHARED u32 queue_keys[ZC_QUEUE * 3], queue_ids[ZC_QUEUE], queued;
    if (LID() == 0) queued = 0;
    zc_load_table(crc_table, crc);

    for (u32 j = 0; j < ZC_STORED_PREFIXES; j++) {
        u64 item = GID() * ZC_STORED_PREFIXES + j;
        if (item < n) {
            u32 pk[3], test[3];
            zc_prefix_keys(cs, plen, MASK_DIGITS(item), crc, pk);
            for (u32 d = 0; d < cs_len; d++) {
                if (!zc_headers_ok(pk, cs[d], headers, checks, nfiles, crc, test)) continue;
                // --known-start: the file type's header, before the costly CRC
                u32 k[3] = {test[0], test[1], test[2]}, i = 0;
                while (i < known_len && zc_dec(k, body[i], crc) == known[i]) i++;
                if (i < known_len) continue;
                u32 id = (u32)(item * cs_len + d), slot = ATOMIC_INC(&queued);
                if (slot < ZC_QUEUE) {
                    queue_keys[3 * slot] = test[0]; queue_keys[3 * slot + 1] = test[1]; queue_keys[3 * slot + 2] = test[2];
                    queue_ids[slot] = id;
                } else {
                    emit_hit(result, id);   // queue full: the CPU checks it
                }
            }
        }
        BARRIER();
        zc_check_queue(queue_keys, queue_ids, &queued, j + 1 == ZC_STORED_PREFIXES, body, body_len, crc32, crc, result);
    }
}

// ================================================================= PDF
// The Standard security handler. R2-R4: MD5 key derivation + RC4; R5: one
// SHA-256; R6: Algorithm 2.B (SHA-256/384/512 over AES-128-CBC output, 64 or
// more data-dependent rounds). Every kernel filters on 32 bits of the check
// value and the CPU confirms each hit.

#define PDF_GROUP 64
// R5/R6 passwords on the GPU (gpu::unsupported_reason sends longer ones to the CPU)
#define PDF_MAX_PW 32

CONSTANT_TABLE u8 PDF_PAD[32] = {
    0x28,0xBF,0x4E,0x5E,0x4E,0x75,0x8A,0x41,0x64,0x00,0x4E,0x56,0xFF,0xFA,0x01,0x08,
    0x2E,0x2E,0x00,0xB6,0xD0,0x68,0x3E,0x80,0x2F,0x0C,0xA9,0xFE,0x64,0x53,0x69,0x7A};

CONSTANT_TABLE u32 MD5_K[64] = {
    0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,
    0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
    0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,
    0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
    0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,
    0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
    0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,
    0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391};

INLINE void md5_init(u32* st) { st[0] = 0x67452301; st[1] = 0xefcdab89; st[2] = 0x98badcfe; st[3] = 0x10325476; }

// Compresses one block of little-endian words; x is left as it was.
INLINE void md5_block(u32* st, const u32* x) {
    u32 a = st[0], b = st[1], c = st[2], d = st[3];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        u32 f; int g, s, j = i & 3;
        if (i < 16)      { f = CHOOSE32(b, c, d); g = i;                s = j == 0 ? 7 : j == 1 ? 12 : j == 2 ? 17 : 22; }
        else if (i < 32) { f = CHOOSE32(d, b, c); g = (5 * i + 1) & 15; s = j == 0 ? 5 : j == 1 ? 9 : j == 2 ? 14 : 20; }
        else if (i < 48) { f = b ^ c ^ d;         g = (3 * i + 5) & 15; s = j == 0 ? 4 : j == 1 ? 11 : j == 2 ? 16 : 23; }
        else             { f = c ^ (b | ~d);      g = (7 * i) & 15;     s = j == 0 ? 6 : j == 1 ? 10 : j == 2 ? 15 : 21; }
        u32 t = d; d = c; c = b;
        b = b + ROTL(a + f + MD5_K[i] + x[g], s);
        a = t;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
}

// The AES S-box, computed (inverses in GF(2^8) and the affine map), not copied.
CONSTANT_TABLE u8 AES_SBOX[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16};

// The AES-128 key schedule (big-endian words), the S-box in shared memory.
INLINE void aes128_expand(LOCAL_AS const u8* SB, const u32* key, u32* rk) {
    for (int i = 0; i < 4; i++) rk[i] = key[i];
    u32 rcon = 1;
    for (int i = 4; i < 44; i++) {
        u32 t = rk[i - 1];
        if ((i & 3) == 0) {
            t = (u32)SB[(t >> 16) & 0xff] << 24 | (u32)SB[(t >> 8) & 0xff] << 16 | (u32)SB[t & 0xff] << 8 | SB[t >> 24];
            t ^= rcon << 24;
            rcon = (rcon << 1) ^ ((rcon & 0x80) ? 0x11b : 0);
        }
        rk[i] = rk[i - 4] ^ t;
    }
}

// RC4 state in shared memory: every work-item's 256 bytes sit in a bank of its
// own (byte j at word (j / 4) * 32 + lane), so the random S[j] accesses of a
// warp's 32 lanes never conflict, and the identity is set a word at a time.
#define RC4_AT(b, j) (b)[(((j) & 0xFCu) << 5) | ((j) & 3u)]

INLINE LOCAL_AS u8* rc4_state(LOCAL_AS u8* S, u32 lid) { return S + (lid >> 5) * (256 * 32) + (lid & 31) * 4; }

INLINE void rc4_identity(LOCAL_AS u8* b) {
    LOCAL_AS u32* w = (LOCAL_AS u32*)b;
    #pragma unroll 16
    for (u32 m = 0; m < 64; m++) w[m * 32] = 0x03020100u + m * 0x04040404u;
}

// One step of the key schedule; si = S[i], loaded the step before. S[i + 1]
// is loaded together with S[j], before the swap's stores, so a step waits for
// one shared-memory load instead of two in a row; the swap itself may have
// written S[i + 1] (when j == i + 1), and then that is the value.
#define RC4_STEP(b, i, j, kb, si) { \
    j = (j + si + (kb)) & 255; \
    u32 sj_ = RC4_AT(b, j), nx_ = RC4_AT(b, ((i) + 1) & 255); \
    RC4_AT(b, i) = (u8)sj_; \
    RC4_AT(b, j) = (u8)si; \
    si = j == (((i) + 1) & 255) ? si : nx_; }

// The first 4 keystream bytes (little-endian) after the key schedule.
INLINE u32 rc4_prga4(LOCAL_AS u8* b) {
    u32 out = 0, j = 0;
    #pragma unroll
    for (u32 q = 1; q <= 4; q++) {
        u32 sa = RC4_AT(b, q);
        j = (j + sa) & 255;
        u32 sj = RC4_AT(b, j);
        RC4_AT(b, q) = (u8)sj;
        RC4_AT(b, j) = (u8)sa;
        out |= (u32)RC4_AT(b, (sa + sj) & 255) << (8 * (q - 1));
    }
    return out;
}

// The first 4 keystream bytes of RC4 with every key byte XORed with x. RC4
// XORs data with its keystream, so 20 passes over the same bytes are the start
// XOR the 20 keystreams: 4 bytes of each are enough. key = little-endian words;
// the usual 16- and 5-byte keys stay in registers through unrolled schedules.
INLINE u32 rc4_ks4(LOCAL_AS u8* b, const u32* key, u32 klen, u32 x) {
    u32 xx = x * 0x01010101u;
    u32 k0 = key[0] ^ xx, k1 = key[1] ^ xx, k2 = key[2] ^ xx, k3 = key[3] ^ xx;
    rc4_identity(b);
    u32 j = 0, si = 0;  // S[0] of the identity
    if (klen == 16) {
        for (u32 i = 0; i < 256; i += 16) {
            RC4_STEP(b, i + 0, j, k0 & 0xff, si);  RC4_STEP(b, i + 1, j, (k0 >> 8) & 0xff, si);  RC4_STEP(b, i + 2, j, (k0 >> 16) & 0xff, si);  RC4_STEP(b, i + 3, j, k0 >> 24, si);
            RC4_STEP(b, i + 4, j, k1 & 0xff, si);  RC4_STEP(b, i + 5, j, (k1 >> 8) & 0xff, si);  RC4_STEP(b, i + 6, j, (k1 >> 16) & 0xff, si);  RC4_STEP(b, i + 7, j, k1 >> 24, si);
            RC4_STEP(b, i + 8, j, k2 & 0xff, si);  RC4_STEP(b, i + 9, j, (k2 >> 8) & 0xff, si);  RC4_STEP(b, i + 10, j, (k2 >> 16) & 0xff, si); RC4_STEP(b, i + 11, j, k2 >> 24, si);
            RC4_STEP(b, i + 12, j, k3 & 0xff, si); RC4_STEP(b, i + 13, j, (k3 >> 8) & 0xff, si); RC4_STEP(b, i + 14, j, (k3 >> 16) & 0xff, si); RC4_STEP(b, i + 15, j, k3 >> 24, si);
        }
    } else if (klen == 5) {
        u32 a0 = k0 & 0xff, a1 = (k0 >> 8) & 0xff, a2 = (k0 >> 16) & 0xff, a3 = k0 >> 24, a4 = k1 & 0xff;
        for (u32 i = 0; i < 255; i += 5) {
            RC4_STEP(b, i, j, a0, si); RC4_STEP(b, i + 1, j, a1, si); RC4_STEP(b, i + 2, j, a2, si); RC4_STEP(b, i + 3, j, a3, si); RC4_STEP(b, i + 4, j, a4, si);
        }
        RC4_STEP(b, 255, j, a0, si);
    } else {
        for (u32 i = 0, t = 0; i < 256; i++) {
            u32 w = t < 4 ? k0 : t < 8 ? k1 : t < 12 ? k2 : k3;
            RC4_STEP(b, i, j, (w >> ((t & 3) << 3)) & 0xff, si);
            t = t + 1 == klen ? 0 : t + 1;
        }
    }
    return rc4_prga4(b);
}

INLINE u32 gf_mul(u32 a, u32 b) {
    u32 r = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) r ^= a;
        a = (a << 1) ^ ((a & 0x80) ? 0x11b : 0);
        b >>= 1;
    }
    return r;
}

// Word 0 of the AES-128 decryption of block c (big-endian words) under key:
// the equivalent inverse cipher, round keys put through InvMixColumns
// (TD[S[x]] is the InvMixColumns of byte x in its column).
#define AES_IMC(w) (TD[SB[(w) >> 24]] ^ ROTL(TD[SB[((w) >> 16) & 0xff]], 24) ^ ROTL(TD[SB[((w) >> 8) & 0xff]], 16) ^ ROTL(TD[SB[(w) & 0xff]], 8))
INLINE u32 aes128_dec_word0(LOCAL_AS const u32* TD, LOCAL_AS const u8* SB, LOCAL_AS const u8* ISB, const u32* key, CONSTANT_AS u32* c) {
    u32 rk[44];
    aes128_expand(SB, key, rk);
    u32 s0 = c[0] ^ rk[40], s1 = c[1] ^ rk[41], s2 = c[2] ^ rk[42], s3 = c[3] ^ rk[43];
    for (int r = 9; r >= 1; r--) {
        u32 k0 = AES_IMC(rk[4 * r]), k1 = AES_IMC(rk[4 * r + 1]), k2 = AES_IMC(rk[4 * r + 2]), k3 = AES_IMC(rk[4 * r + 3]);
        u32 t0 = TD[s0 >> 24] ^ ROTL(TD[(s3 >> 16) & 0xff], 24) ^ ROTL(TD[(s2 >> 8) & 0xff], 16) ^ ROTL(TD[s1 & 0xff], 8) ^ k0;
        u32 t1 = TD[s1 >> 24] ^ ROTL(TD[(s0 >> 16) & 0xff], 24) ^ ROTL(TD[(s3 >> 8) & 0xff], 16) ^ ROTL(TD[s2 & 0xff], 8) ^ k1;
        u32 t2 = TD[s2 >> 24] ^ ROTL(TD[(s1 >> 16) & 0xff], 24) ^ ROTL(TD[(s0 >> 8) & 0xff], 16) ^ ROTL(TD[s3 & 0xff], 8) ^ k2;
        u32 t3 = TD[s3 >> 24] ^ ROTL(TD[(s2 >> 16) & 0xff], 24) ^ ROTL(TD[(s1 >> 8) & 0xff], 16) ^ ROTL(TD[s0 & 0xff], 8) ^ k3;
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }
    return ((u32)ISB[s0 >> 24] << 24 | (u32)ISB[(s3 >> 16) & 0xff] << 16 | (u32)ISB[(s2 >> 8) & 0xff] << 8 | ISB[s1 & 0xff]) ^ rk[0];
}

// Could these be the first two bytes of a zlib stream (RFC 1950 header)? About 1 in 2000 is.
INLINE int zlib_header(u32 b0, u32 b1) {
    return (b0 & 0x0f) == 8 && (b0 >> 4) <= 7 && (b1 & 0x20) == 0 && ((b0 << 8) | b1) % 31 == 0;
}

// MD5 of the 16 bytes st, in place (the 50 extra rounds of R3/R4 with a
// 128-bit key: the message words after the key are constants).
INLINE void md5_of16(u32* st) {
    u32 w[16] = {st[0], st[1], st[2], st[3], 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16 * 8, 0};
    md5_init(st);
    md5_block(st, w);
}

// mode 0: the user password (msg = the rest of the first MD5's message, padded);
// mode 1: the owner password when the user password is empty (O must decrypt
// to the bare padding); mode 2: the candidate is the file key itself (40-bit key search).
// Hit when the XOR of the `rounds` keystreams (key ^ 0, key ^ 1, ...) is `want`.
// A work-item takes a prefix and tries every last character after it.
//
// probe (mode 0, 128-bit key): an encrypted FlateDecode stream of the document
// is decrypted first, which costs one MD5 and one RC4 key schedule (1: RC4) or
// one AES block (2: AES-128) instead of the 20 schedules of the /U check: its
// first two bytes must be a zlib header, which 1999 of 2000 wrong passwords
// fail. pmsg = the object key's MD5 message after the file key (object number,
// generation[, "sAlT"], padding); pdata = RC4: the first data bytes
// (little-endian); AES: the IV's first word and the first block (big-endian).
KERNEL_GROUP(PDF_GROUP)
void pdf_rc4(MASK_PARAMS, u32 mode, u32 rev, u32 key_len, u32 rounds, u32 want,
             CONSTANT_AS u32* msg, u32 msg_blocks, u32 probe, CONSTANT_AS u32* pmsg, CONSTANT_AS u32* pdata,
             GLOBAL_AS u32* result) {
    // u32: the state is set a word at a time, and a u8 array need not be word-aligned
    SHARED u32 S[64 * PDF_GROUP];
    SHARED u32 TD[256];
    SHARED u8 SB[256], ISB[256];
    if (probe == 2) {
        for (u32 i = LID(); i < 256; i += LSIZE()) { SB[i] = AES_SBOX[i]; ISB[AES_SBOX[i]] = (u8)i; }
        BARRIER();
        for (u32 i = LID(); i < 256; i += LSIZE()) {
            u32 is = ISB[i];
            TD[i] = gf_mul(is, 14) << 24 | gf_mul(is, 9) << 16 | gf_mul(is, 13) << 8 | gf_mul(is, 11);
        }
        BARRIER();
    }
    u64 gid = GID();
    if (gid >= n) return;
    LOCAL_AS u8* b = rc4_state((LOCAL_AS u8*)S, LID());

    // the prefix (all but the last character) as little-endian words; only 32 bytes count
    u32 p[8];
    #pragma unroll
    for (int q = 0; q < 8; q++) p[q] = 0;
    Digits d = MASK_DIGITS(gid);
    for (int i = (int)plen - 2; i >= 32; i--) next_digit(&d);
    #pragma unroll
    for (int i = 31; i >= 0; i--)
        if (i < (int)plen - 1) p[i >> 2] |= (u32)cs[next_digit(&d)] << ((i & 3) << 3);
    // the padding after the password
    #pragma unroll
    for (int i = 0; i < 32; i++)
        if (i >= (int)plen) p[i >> 2] |= (u32)PDF_PAD[(i - plen) & 31] << ((i & 3) << 3);  // & 31: a load hoisted above the test stays in bounds
    u32 lw = (plen - 1) >> 2, ls = ((plen - 1) & 3) << 3;

    for (u32 c = 0; c < cs_len; c++) {
        u32 ch = cs[c], key[4];
        if (mode == 2) {
            #pragma unroll
            for (int q = 0; q < 4; q++) key[q] = p[q] | ((u32)q == lw ? ch << ls : 0);
        } else {
            u32 x[16], st[4];
            #pragma unroll
            for (int q = 0; q < 8; q++) x[q] = p[q] | ((u32)q == lw ? ch << ls : 0);
            md5_init(st);
            if (mode == 0) {
                #pragma unroll
                for (int q = 0; q < 8; q++) x[8 + q] = msg[q];
                md5_block(st, x);
                for (u32 blk = 1; blk < msg_blocks; blk++) {
                    #pragma unroll
                    for (int q = 0; q < 16; q++) x[q] = msg[8 + (blk - 1) * 16 + q];
                    md5_block(st, x);
                }
            } else {
                #pragma unroll
                for (int q = 8; q < 16; q++) x[q] = 0;
                x[8] = 0x80;
                x[14] = 32 * 8;
                md5_block(st, x);
            }
            if (rev >= 3 && (mode == 1 || key_len == 16)) {
                for (int it = 0; it < 50; it++) md5_of16(st);
            } else if (rev >= 3) {
                // 50 more MD5s of the first `len` bytes
                u32 len = key_len;
                for (int it = 0; it < 50; it++) {
                    u32 w[16];
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        u32 lo = (u32)q * 4;
                        u32 v = lo >= len ? 0 : len - lo >= 4 ? st[q] : st[q] & ((1u << ((len - lo) * 8)) - 1);
                        w[q] = v | ((u32)q == (len >> 2) ? 0x80u << ((len & 3) << 3) : 0);
                    }
                    #pragma unroll
                    for (int q = 4; q < 16; q++) w[q] = (u32)q == (len >> 2) ? 0x80u << ((len & 3) << 3) : 0;
                    w[14] = len * 8;
                    md5_init(st);
                    md5_block(st, w);
                }
            }
            #pragma unroll
            for (int q = 0; q < 4; q++) key[q] = st[q];
            if (probe) {
                // the stream's object key: MD5(file key, object number, generation[, "sAlT"])
                u32 ow[16], ok[4];
                #pragma unroll
                for (int q = 0; q < 4; q++) ow[q] = st[q];
                #pragma unroll
                for (int q = 4; q < 16; q++) ow[q] = pmsg[q - 4];
                md5_init(ok);
                md5_block(ok, ow);
                u32 b0, b1;
                if (probe == 1) {
                    u32 plain = pdata[0] ^ rc4_ks4(b, ok, 16, 0);
                    b0 = plain & 0xff;
                    b1 = (plain >> 8) & 0xff;
                } else {
                    u32 kbe[4];
                    #pragma unroll
                    for (int q = 0; q < 4; q++) kbe[q] = BSWAP32(ok[q]);
                    u32 plain = aes128_dec_word0(TD, SB, ISB, kbe, pdata + 1) ^ pdata[0];
                    b0 = plain >> 24;
                    b1 = (plain >> 16) & 0xff;
                }
                if (!zlib_header(b0, b1)) continue;
            }
        }
        u32 acc = 0;
        for (u32 r = 0; r < rounds; r++) acc ^= rc4_ks4(b, key, key_len, r);
        if (acc == want) emit_hit(result, (u32)(gid * cs_len + c));
    }
}

// SHA-256 rounds 0-60 only: the final word 3 is st[3] + the value of a after
// round 60 (it moves on to b, c and d), so the last 3 rounds are skipped.
INLINE u32 sha256_word3(const u32* st, u32* w) {
    u32 a=st[0], b=st[1], c=st[2], d=st[3], e=st[4], f=st[5], g=st[6], h=st[7];
    #pragma unroll
    for (int i = 0; i < 61; i++) {
        if (i >= 16)
            w[i & 15] += SSIG1(w[(i - 2) & 15]) + w[(i - 7) & 15] + SSIG0(w[(i - 15) & 15]);
        u32 t1 = ADD_FMA(h, BSIG1(e) + CH(e, f, g) + K256[i] + w[i & 15]);
        u32 t2 = ADD_FMA(BSIG0(a), MAJ(a, b, c));
        h = g; g = f; f = e; e = ADD_FMA(d, t1); d = c; c = b; b = a; a = ADD_FMA(t1, t2);
    }
    return st[3] + a;
}

// SHA-256 rounds first..last (literals after inlining) on the state s, which
// they update; returns a. The message schedule runs from round 16 on, so a
// first round below 16 is all it takes to start in the middle.
INLINE u32 sha256_rounds_to(u32* s, u32* w, const int first, const int last) {
    u32 a=s[0], b=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        if (i < first || i > last) continue;
        if (i >= 16)
            w[i & 15] += SSIG1(w[(i - 2) & 15]) + w[(i - 7) & 15] + SSIG0(w[(i - 15) & 15]);
        u32 t1 = ADD_FMA(h, BSIG1(e) + CH(e, f, g) + K256[i] + w[i & 15]);
        u32 t2 = ADD_FMA(BSIG0(a), MAJ(a, b, c));
        h = g; g = f; f = e; e = ADD_FMA(d, t1); d = c; c = b; b = a; a = ADD_FMA(t1, t2);
    }
    s[0]=a; s[1]=b; s[2]=c; s[3]=d; s[4]=e; s[5]=f; s[6]=g; s[7]=h;
    return a;
}

// The password prefix (all but its last character) as big-endian words.
INLINE void prefix_be(Digits d, CONSTANT_AS u8* cs, u32 plen, u32* p) {
    #pragma unroll
    for (int q = 0; q < 8; q++) p[q] = 0;
    #pragma unroll
    for (int i = 31; i >= 0; i--)
        if (i < (int)plen - 1) p[i >> 2] |= (u32)cs[next_digit(&d)] << (24 - ((i & 3) << 3));
}

// R5 user password, one SHA-256 block: password, the 8-byte salt (s0, s1),
// 0x80, the length. Called with plen as a literal, so the compiler knows where
// everything sits and drops the message words that are zero.
INLINE void r5_user(const u32 plen, const u32* p, u32 s0, u32 s1, CONSTANT_AS u8* cs, u32 cs_len, u32 want, u64 gid, GLOBAL_AS u32* result) {
    const u32 at = plen >> 2, sh = (plen & 3) << 3;
    u32 m[16];
    #pragma unroll
    for (int q = 0; q < 16; q++) {
        int k = q - (int)at;
        u32 cur = k == 0 ? s0 : k == 1 ? s1 : k == 2 ? 0x80000000u : 0;
        u32 prev = k == 1 ? s0 : k == 2 ? s1 : k == 3 ? 0x80000000u : 0;
        u32 t = sh == 0 ? cur : (cur >> sh) | (prev << ((32 - sh) & 31));
        m[q] = (q < 8 ? p[q] : 0) | t;
    }
    m[15] = (plen + 8) * 8;
    const u32 lw = (plen - 1) >> 2, ls = 24 - (((plen - 1) & 3) << 3);
    // the rounds before the word with the last character are the same for all of them
    u32 pre[8];
    sha256_init(pre);
    sha256_rounds_to(pre, m, 0, (int)lw - 1);
    // so are the parts of schedule words 16-31 that come from the other message words
    u32 part[16];
    #pragma unroll
    for (int t = 16; t < 32; t++) {
        u32 v = 0;
        if (t - 2 < 16 && t - 2 != (int)lw) v += SSIG1(m[(t - 2) & 15]);
        if (t - 7 < 16 && t - 7 != (int)lw) v += m[(t - 7) & 15];
        if (t - 15 < 16 && t - 15 != (int)lw) v += SSIG0(m[(t - 15) & 15]);
        if (t - 16 != (int)lw) v += m[(t - 16) & 15];
        part[t - 16] = v;
    }
    for (u32 c = 0; c < cs_len; c++) {
        u32 w[16];
        #pragma unroll
        for (int q = 0; q < 16; q++) w[q] = m[q] | ((u32)q == lw ? (u32)cs[c] << ls : 0);
        u32 a=pre[0], b=pre[1], cc=pre[2], dd=pre[3], e=pre[4], f=pre[5], g=pre[6], h=pre[7];
        #pragma unroll
        for (int i = 0; i <= 56; i++) {
            if (i < (int)lw) continue;
            if (i >= 32) {
                w[i & 15] += SSIG1(w[(i - 2) & 15]) + w[(i - 7) & 15] + SSIG0(w[(i - 15) & 15]);
            } else if (i >= 16) {
                // the precomputed part, plus the taps that are computed words or the last character's
                u32 v = part[i - 16];
                if (i - 2 >= 16 || i - 2 == (int)lw) v += SSIG1(w[(i - 2) & 15]);
                if (i - 7 >= 16 || i - 7 == (int)lw) v += w[(i - 7) & 15];
                if (i - 15 >= 16 || i - 15 == (int)lw) v += SSIG0(w[(i - 15) & 15]);
                if (i - 16 == (int)lw) v += w[(i - 16) & 15];
                w[i & 15] = v;
            }
            u32 t1 = ADD_FMA(h, BSIG1(e) + CH(e, f, g) + K256[i] + w[i & 15]);
            u32 t2 = ADD_FMA(BSIG0(a), MAJ(a, b, cc));
            h = g; g = f; f = e; e = ADD_FMA(dd, t1); dd = cc; cc = b; b = a; a = ADD_FMA(t1, t2);
        }
        if (a == want) emit_hit(result, (u32)(gid * cs_len + c));
    }
}

#define R5_CASE(L) case L: r5_user(L, p, s0, s1, cs, cs_len, want, gid, result); break;

// R5, user password: word 3 of SHA-256(password, salt) is `want`.
KERNEL void pdf_r5(MASK_PARAMS, u32 s0, u32 s1, u32 want, GLOBAL_AS u32* result) {
    u64 gid = GID();
    if (gid >= n) return;
    u32 p[8];
    prefix_be(MASK_DIGITS(gid), cs, plen, p);
    switch (plen) {
        R5_CASE(1) R5_CASE(2) R5_CASE(3) R5_CASE(4) R5_CASE(5) R5_CASE(6) R5_CASE(7) R5_CASE(8)
        R5_CASE(9) R5_CASE(10) R5_CASE(11) R5_CASE(12) R5_CASE(13) R5_CASE(14) R5_CASE(15) R5_CASE(16)
        default: r5_user(plen, p, s0, s1, cs, cs_len, want, gid, result);
    }
}

// R5, owner password: word 3 of SHA-256(password, tail) is `want`, two blocks.
// tail = the salt, U and the 0x80 that ends the message, as big-endian words,
// shifted in registers to where the password ends.
KERNEL void pdf_r5_owner(MASK_PARAMS, CONSTANT_AS u32* tail, u32 tail_words, u32 extra_len, u32 want, GLOBAL_AS u32* result) {
    u64 gid = GID();
    if (gid >= n) return;
    u32 p[8];
    prefix_be(MASK_DIGITS(gid), cs, plen, p);
    u32 total = plen + extra_len, at = plen >> 2, s = (plen & 3) << 3;
    u32 two = total + 9 > 64;
    u32 len_at = two ? 31 : 15;
    u32 m[32];
    #pragma unroll
    for (int q = 0; q < 32; q++) {
        // indexes kept in bounds even where the test is false (loads may be hoisted above it)
        u32 k = (u32)(q - (int)at), kp = k - 1;
        u32 cur = k < tail_words ? tail[k < tail_words ? k : 0] : 0;
        u32 prev = kp < tail_words ? tail[kp < tail_words ? kp : 0] : 0;
        u32 t = s == 0 ? cur : (cur >> s) | (prev << (32 - s));
        m[q] = (q < 8 ? p[q] : 0) | t | ((u32)q == len_at ? total * 8 : 0);
    }
    u32 lw = (plen - 1) >> 2, ls = 24 - (((plen - 1) & 3) << 3);
    for (u32 c = 0; c < cs_len; c++) {
        u32 ch = (u32)cs[c] << ls;
        u32 w[16], st[8];
        #pragma unroll
        for (int q = 0; q < 16; q++) w[q] = m[q] | ((u32)q == lw ? ch : 0);
        sha256_init(st);
        if (two) {
            sha256_block(st, w);
            #pragma unroll
            for (int q = 0; q < 16; q++) w[q] = m[16 + q];
        }
        if (sha256_word3(st, w) == want) emit_hit(result, (u32)(gid * cs_len + c));
    }
}

INLINE void put_be(u32* w, u32 pos, u32 byte) { w[pos >> 2] |= byte << (24 - ((pos & 3) << 3)); }

// ---------------------------------------------------- SHA-384/512, AES-128 (R6)
// Constants computed, not copied: K512 and the IVs from cube and square roots
// of the primes, the S-box from inverses in GF(2^8).
CONSTANT_TABLE u64 K512[80] = {
    0x428a2f98d728ae22,0x7137449123ef65cd,0xb5c0fbcfec4d3b2f,0xe9b5dba58189dbbc,0x3956c25bf348b538,0x59f111f1b605d019,0x923f82a4af194f9b,0xab1c5ed5da6d8118,
    0xd807aa98a3030242,0x12835b0145706fbe,0x243185be4ee4b28c,0x550c7dc3d5ffb4e2,0x72be5d74f27b896f,0x80deb1fe3b1696b1,0x9bdc06a725c71235,0xc19bf174cf692694,
    0xe49b69c19ef14ad2,0xefbe4786384f25e3,0x0fc19dc68b8cd5b5,0x240ca1cc77ac9c65,0x2de92c6f592b0275,0x4a7484aa6ea6e483,0x5cb0a9dcbd41fbd4,0x76f988da831153b5,
    0x983e5152ee66dfab,0xa831c66d2db43210,0xb00327c898fb213f,0xbf597fc7beef0ee4,0xc6e00bf33da88fc2,0xd5a79147930aa725,0x06ca6351e003826f,0x142929670a0e6e70,
    0x27b70a8546d22ffc,0x2e1b21385c26c926,0x4d2c6dfc5ac42aed,0x53380d139d95b3df,0x650a73548baf63de,0x766a0abb3c77b2a8,0x81c2c92e47edaee6,0x92722c851482353b,
    0xa2bfe8a14cf10364,0xa81a664bbc423001,0xc24b8b70d0f89791,0xc76c51a30654be30,0xd192e819d6ef5218,0xd69906245565a910,0xf40e35855771202a,0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,0x1e376c085141ab53,0x2748774cdf8eeb99,0x34b0bcb5e19b48a8,0x391c0cb3c5c95a63,0x4ed8aa4ae3418acb,0x5b9cca4f7763e373,0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,0x78a5636f43172f60,0x84c87814a1f0ab72,0x8cc702081a6439ec,0x90befffa23631e28,0xa4506cebde82bde9,0xbef9a3f7b2c67915,0xc67178f2e372532b,
    0xca273eceea26619c,0xd186b8c721c0c207,0xeada7dd6cde0eb1e,0xf57d4f7fee6ed178,0x06f067aa72176fba,0x0a637dc5a2c898a6,0x113f9804bef90dae,0x1b710b35131c471b,
    0x28db77f523047d84,0x32caab7b40c72493,0x3c9ebe0a15c9bebc,0x431d67c49c100d4c,0x4cc5d4becb3e42b6,0x597f299cfc657e2a,0x5fcb6fab3ad6faec,0x6c44198c4a475817};
CONSTANT_TABLE u64 SHA512_IV[8] = {
    0x6a09e667f3bcc908,0xbb67ae8584caa73b,0x3c6ef372fe94f82b,0xa54ff53a5f1d36f1,0x510e527fade682d1,0x9b05688c2b3e6c1f,0x1f83d9abfb41bd6b,0x5be0cd19137e2179};
CONSTANT_TABLE u64 SHA384_IV[8] = {
    0xcbbb9d5dc1059ed8,0x629a292a367cd507,0x9159015a3070dd17,0x152fecd8f70e5939,0x67332667ffc00b31,0x8eb44a8768581511,0xdb0c2e0d64f98fa7,0x47b5481dbefa4fa4};
#define ROTR64(x, n) (((x) >> (n)) | ((x) << (64 - (n))))

INLINE void sha512_block(u64* st, u64* w) {
    u64 a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    #pragma unroll
    for (int i = 0; i < 80; i++) {
        if (i >= 16) {
            u64 w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            w[i & 15] += (ROTR64(w2, 19) ^ ROTR64(w2, 61) ^ (w2 >> 6)) + w[(i - 7) & 15] + (ROTR64(w15, 1) ^ ROTR64(w15, 8) ^ (w15 >> 7));
        }
        u64 t1 = h + (ROTR64(e, 14) ^ ROTR64(e, 18) ^ ROTR64(e, 41)) + ((e & f) ^ (~e & g)) + K512[i] + w[i & 15];
        u64 t2 = (ROTR64(a, 28) ^ ROTR64(a, 34) ^ ROTR64(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// SHA-256, -384 or -512 fed 32-bit big-endian words (all Algorithm 2.B hashes are whole words).
typedef struct {
    u32 kind;   // 0 SHA-256, 1 SHA-384, 2 SHA-512
    u32 words;  // words in the block being filled
    u32 s32[8], w32[16];
    u64 s64[8], w64[16];
} pdf_hash;

INLINE void ph_init(pdf_hash* h, u32 kind) {
    h->kind = kind;
    h->words = 0;
    if (kind == 0) sha256_init(h->s32);
    else for (int i = 0; i < 8; i++) h->s64[i] = kind == 1 ? SHA384_IV[i] : SHA512_IV[i];
}

INLINE void ph_word(pdf_hash* h, u32 v) {
    u32 q = h->words++;
    if (h->kind == 0) {
        h->w32[q] = v;
        if (h->words == 16) { sha256_block(h->s32, h->w32); h->words = 0; }
    } else {
        if (q & 1) h->w64[q >> 1] |= v; else h->w64[q >> 1] = (u64)v << 32;
        if (h->words == 32) { sha512_block(h->s64, h->w64); h->words = 0; }
    }
}

// Pads `bytes` of input and writes the digest as big-endian words (8, 12 or 16).
INLINE void ph_final(pdf_hash* h, u32 bytes, u32* out) {
    u32 per = h->kind == 0 ? 16 : 32;
    ph_word(h, 0x80000000);
    while (h->words != per - 2) ph_word(h, 0);
    ph_word(h, 0);
    ph_word(h, bytes * 8);
    if (h->kind == 0) {
        for (int i = 0; i < 8; i++) out[i] = h->s32[i];
    } else {
        u32 n64 = h->kind == 1 ? 6 : 8;
        for (u32 i = 0; i < n64; i++) { out[2 * i] = (u32)(h->s64[i] >> 32); out[2 * i + 1] = (u32)h->s64[i]; }
    }
}

// One AES-128 block of big-endian words, T-table form (TE = Te0; Te1-Te3 are its rotations).
INLINE void aes128_encrypt(LOCAL_AS const u32* TE, LOCAL_AS const u8* SB, const u32* rk, u32* s) {
    u32 s0 = s[0] ^ rk[0], s1 = s[1] ^ rk[1], s2 = s[2] ^ rk[2], s3 = s[3] ^ rk[3];
    for (int r = 1; r < 10; r++) {
        u32 t0 = TE[s0 >> 24] ^ ROTL(TE[(s1 >> 16) & 0xff], 24) ^ ROTL(TE[(s2 >> 8) & 0xff], 16) ^ ROTL(TE[s3 & 0xff], 8) ^ rk[4 * r];
        u32 t1 = TE[s1 >> 24] ^ ROTL(TE[(s2 >> 16) & 0xff], 24) ^ ROTL(TE[(s3 >> 8) & 0xff], 16) ^ ROTL(TE[s0 & 0xff], 8) ^ rk[4 * r + 1];
        u32 t2 = TE[s2 >> 24] ^ ROTL(TE[(s3 >> 16) & 0xff], 24) ^ ROTL(TE[(s0 >> 8) & 0xff], 16) ^ ROTL(TE[s1 & 0xff], 8) ^ rk[4 * r + 2];
        u32 t3 = TE[s3 >> 24] ^ ROTL(TE[(s0 >> 16) & 0xff], 24) ^ ROTL(TE[(s1 >> 8) & 0xff], 16) ^ ROTL(TE[s2 & 0xff], 8) ^ rk[4 * r + 3];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }
    s[0] = ((u32)SB[s0 >> 24] << 24 | (u32)SB[(s1 >> 16) & 0xff] << 16 | (u32)SB[(s2 >> 8) & 0xff] << 8 | SB[s3 & 0xff]) ^ rk[40];
    s[1] = ((u32)SB[s1 >> 24] << 24 | (u32)SB[(s2 >> 16) & 0xff] << 16 | (u32)SB[(s3 >> 8) & 0xff] << 8 | SB[s0 & 0xff]) ^ rk[41];
    s[2] = ((u32)SB[s2 >> 24] << 24 | (u32)SB[(s3 >> 16) & 0xff] << 16 | (u32)SB[(s0 >> 8) & 0xff] << 8 | SB[s1 & 0xff]) ^ rk[42];
    s[3] = ((u32)SB[s3 >> 24] << 24 | (u32)SB[(s0 >> 16) & 0xff] << 16 | (u32)SB[(s1 >> 8) & 0xff] << 8 | SB[s2 & 0xff]) ^ rk[43];
}

// R6, Algorithm 2.B: K = SHA-256(password, salt, udata); then rounds of
// E = AES-128-CBC(key K[0..16], iv K[16..32]) of 64 x (password, K, udata) and
// K = SHA-256/384/512(E) by the first 16 bytes of E mod 3, at least 64 of
// them, until E's last byte <= round - 32. E is hashed as it is encrypted,
// block by block, so its up to 15 KB are never stored.
KERNEL_GROUP(PDF_GROUP)
void pdf_r6(MASK_PARAMS, CONSTANT_AS u8* salt, CONSTANT_AS u8* udata, u32 ulen, u32 want, GLOBAL_AS u32* result) {
    SHARED u32 TE[256];
    SHARED u8 SB[256];
    for (u32 i = LID(); i < 256; i += LSIZE()) {
        u32 s = AES_SBOX[i];
        u32 s2 = ((s << 1) ^ ((s & 0x80) ? 0x1b : 0)) & 0xff;
        TE[i] = s2 << 24 | s << 16 | s << 8 | (s2 ^ s);
        SB[i] = (u8)s;
    }
    BARRIER();
    u64 gid = GID();
    if (gid >= n) return;

    u8 pw[PDF_MAX_PW];
    Digits d = MASK_DIGITS(gid);
    for (int i = (int)plen - 1; i >= 0; i--) pw[i] = cs[next_digit(&d)];

    u32 k[16];
    {
        u32 w[32];
        for (int i = 0; i < 32; i++) w[i] = 0;
        u32 p = 0;
        for (u32 i = 0; i < plen; i++) put_be(w, p++, pw[i]);
        for (u32 i = 0; i < 8; i++) put_be(w, p++, salt[i]);
        for (u32 i = 0; i < ulen; i++) put_be(w, p++, udata[i]);
        put_be(w, p, 0x80);
        u32 blocks = (p + 8) / 64 + 1;
        w[blocks * 16 - 1] = p * 8;
        u32 st[8];
        sha256_init(st);
        sha256_block(st, w);
        if (blocks == 2) sha256_block(st, w + 16);
        for (int i = 0; i < 8; i++) k[i] = st[i];
    }
    u32 klen = 32;
    pdf_hash h;
    for (u32 round = 1; ; round++) {
        u32 rk[44];
        aes128_expand(SB, k, rk);
        u32 iv[4] = {k[4], k[5], k[6], k[7]};
        u32 unit = plen + klen + ulen, p = 0;
        for (u32 b = 0; b < 4 * unit; b++) {
            for (int q = 0; q < 4; q++) {
                u32 v = 0;
                for (int r = 0; r < 4; r++) {
                    u32 byte = p < plen ? pw[p]
                             : p < plen + klen ? (k[(p - plen) >> 2] >> (24 - (((p - plen) & 3) << 3))) & 0xff
                             : udata[p - plen - klen];
                    v = v << 8 | byte;
                    p = p + 1 == unit ? 0 : p + 1;
                }
                iv[q] ^= v;
            }
            aes128_encrypt(TE, SB, rk, iv);
            if (b == 0) {
                u32 sum = 0;
                for (int q = 0; q < 4; q++) sum += (iv[q] >> 24) + ((iv[q] >> 16) & 0xff) + ((iv[q] >> 8) & 0xff) + (iv[q] & 0xff);
                ph_init(&h, sum % 3);
            }
            for (int q = 0; q < 4; q++) ph_word(&h, iv[q]);
        }
        u32 last = iv[3] & 0xff;
        klen = h.kind == 0 ? 32 : h.kind == 1 ? 48 : 64;
        ph_final(&h, 64 * unit, k);
        if (round >= 64 && last <= round - 32) break;
    }
    if (k[0] == want) emit_hit(result, (u32)gid);
}
