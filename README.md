# unlockit

<p align="center">
  <img src="assets/icon.png" width="160" alt="unlockit icon: a folder with its zipper open and bytes spilling out"/>
</p>

<p align="center">
  <b>Password recovery for encrypted RAR, ZIP and 7z archives and PDF documents, accelerated on the GPU.</b>
</p>

<p align="center">
  <a href="https://github.com/Lechnio/unlockit/actions/workflows/build.yml"><img src="https://img.shields.io/github/actions/workflow/status/Lechnio/unlockit/build.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=build" alt="Build"/></a>
  <a href="https://github.com/Lechnio/unlockit/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/Lechnio/unlockit/tests.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=tests" alt="Tests"/></a>
  <img src="https://img.shields.io/badge/Windows-x64-0078D4?style=flat-square&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0wIDBoMTF2MTFIMHptMTMgMGgxMXYxMUgxM3pNMCAxM2gxMXYxMUgwem0xMyAwaDExdjExSDEzeiIvPjwvc3ZnPg==" alt="Windows x64"/>
  <img src="https://img.shields.io/badge/CUDA-NVIDIA-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA on NVIDIA"/>
  <img src="https://img.shields.io/badge/OpenCL-AMD%20%7C%20Intel%20%7C%20NVIDIA-ED1C24?style=flat-square&logo=khronosgroup&logoColor=white" alt="OpenCL on AMD, Intel and NVIDIA"/>
  <img src="https://img.shields.io/badge/Rust-2024-B7410E?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"/>
  <img src="https://img.shields.io/badge/RAR%20%7C%20ZIP%20%7C%207z%20%7C%20PDF-supported-4C9A2A?style=flat-square" alt="RAR, ZIP, 7z and PDF"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-A42E2B?style=flat-square&logo=gnu&logoColor=white" alt="GPL-3.0"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/Lechnio"><img src="https://img.shields.io/badge/Support%20my%20work-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" alt="Support my work"/></a>
</p>

A single executable (`unlockit.exe`) for analyzing and recovering the password
of a RAR, ZIP or 7z archive or a PDF document. There is nothing to install: it does not need
WinRAR, 7-Zip, hashcat or John. It computes on the GPU (CUDA on NVIDIA, OpenCL
on the others; drivers loaded dynamically), and on the CPU only where the GPU
cannot help.

Using it takes no options: start `unlockit.exe` and drop the file into its
window (or drop the file onto `unlockit.exe`, or run `unlockit file.pdf`). An
automatic attack then tries digits, letters and everything else, the cheapest
first; the characters, lengths or a dictionary can be chosen when wanted. The
window is the same on Windows and Linux (egui, no GTK or Qt needed).

## Compared with hashcat

hashcat is an excellent universal tool, but it only ever sees a hash. unlockit
is built for these formats and works on the whole file, so it is faster on
every one of them, on some by an order of magnitude.

[hashcat](https://github.com/hashcat/hashcat) **8.1.0** against unlockit on the
same RTX 4070 Ti SUPER and the same targets. unlockit runs with its default
(`--gpu-api auto`: on NVIDIA it measures CUDA and OpenCL at start-up and keeps
the faster one); hashcat runs on whichever of its CUDA and OpenCL backends was
faster for the format.

| Format (hashcat mode) | unlockit | hashcat 8.1.0 | unlockit vs hashcat |
|---|---|---|---|
| RAR5, KDF 2^15 (`-m 13000`) | 147 k H/s | 136 k H/s (CUDA) | 1.1× |
| RAR 3.x `-hp` (`-m 12500`) | 197 k H/s | 150 k H/s (CUDA) | 1.3× |
| RAR 3.x stored 4 KB file (`-m 23700`) | 197 k H/s | 121 k H/s (OpenCL) | 1.6× |
| ZIP AES-128 (`-m 13600`) | 11.2 M H/s | 10.7 M H/s (CUDA) | 1.05× |
| ZIP AES-192 (`-m 13600`) | 11.2 M H/s | 10.6 M H/s (CUDA) | 1.05× |
| ZIP AES-256 (`-m 13600`) | 11.2 M H/s | 10.6 M H/s (CUDA) | 1.05× |
| ZipCrypto deflate, 64 KB file (`-m 17200`) | 50.0 G H/s | 16.0 G H/s (OpenCL) | 3.1× |
| ZipCrypto stored, 1 KB file (`-m 17210`) | 38.3 G H/s | 2.0 G H/s (CUDA) | 19× |
| ZipCrypto stored, 64 KB file (`-m 17210`) | 1.99 G H/s | 27.6 M H/s (OpenCL) | 72× |
| 7z, encrypted header (`-m 11600`) | 54.1 k H/s | 40.1 k H/s (OpenCL) | 1.3× |
| PDF R2, RC4 40-bit (`-m 10400`) | 2.38 G H/s | 1.98 G H/s | 1.2× |
| PDF R2, every file key (`-m 10410`) | 2.64 G H/s | 2.08 G H/s | 1.27× |
| PDF R3/R4 from the document, RC4 (`-m 10500`) | 738 M H/s | 104 M H/s | 7.1× |
| PDF R4 from the document, AES-128 (`-m 10500`) | 850 M H/s | 104 M H/s | 8.2× |
| PDF R3/R4 from a `$pdf$` hash (`-m 10500`) | 123 M H/s | 104 M H/s | 1.18× |
| PDF R5, Acrobat 9 (`-m 10600`) | 12.0 G H/s | 11.3 G H/s | 1.06× |
| PDF R6, PDF 2.0 (`-m 10700`) | 267 k H/s | 10.8 k H/s | 25× |

The PDF R3/R4 lead comes from the document itself, which a hash does not
carry: an encrypted FlateDecode stream must decrypt to a zlib header, and that
takes one MD5 and one RC4 key schedule (or one AES block) per password instead
of the 20 RC4 key schedules of the /U check, which then runs only for the 1 in
2000 passwords that pass. hashcat figures: `hashcat -b -m <mode>`.

## Supported archives

| Format | Encryption | Detection + hash (hashcat mode) | CPU cracking | GPU cracking |
|---|---|---|---|---|
| RAR5 (WinRAR 5+) | AES-256, PBKDF2-SHA256 | ✅ (`-m 13000`) | ✅ | ✅ |
| RAR 3.x/4.x `-hp` | AES-128, SHA-1 ×262144 | ✅ (`-m 12500`) | ✅ | ✅ (ASCII character sets) |
| RAR 3.x/4.x files (stored) | AES-128 | ✅ (`-m 23700`) | ✅ | ✅ (ASCII character sets) |
| RAR 3.x/4.x files (compressed) | AES-128 | ✅ (`-m 23800`) | ❌ (hash only) | ❌ |
| ZIP ZipCrypto | PKWARE (weak) | ✅ (`-m 17200` deflate, `-m 17210` stored) | ✅ | ✅ (stored and deflated files) |
| ZIP WinZip AES | AES-128/192/256 | ✅ (`-m 13600`) | ✅ | ✅ |
| 7z (7-Zip) | AES-256, SHA-256 ×2^19 | ✅ (`-m 11600`) | ✅ | ✅ (ASCII character sets) |
| PDF 1.1-1.3 (R2) | RC4 40-bit | ✅ (`-m 10400`, key `-m 10410`) | ✅ | ✅ + every file key |
| PDF 1.4-1.7 (R3/R4) | RC4 40-128-bit, AES-128 | ✅ (`-m 10500`) | ✅ | ✅ |
| PDF, Acrobat 9 (R5) | AES-256, one SHA-256 | ✅ (`-m 10600`) | ✅ | ✅ (up to 32 characters) |
| PDF 2.0 (R6) | AES-256, SHA-2 + AES ×64+ | ✅ (`-m 10700`) | ✅ | ✅ (up to 32 characters) |

For 7z, files compressed with LZMA, LZMA2, PPMd, BZip2, Deflate or stored are
supported, and so are archives with encrypted file names (`-mhe`). hashcat 8.1.0
rejects 7z hashes of PPMd and BZip2 data, but unlockit cracks them itself. When 7-Zip also put a
filter such as BCJ (used for executables) behind the compression, a match can
only be checked by an exact unpack: it is reported as a *possible password*.
`.tar.gz` and `.tgz` have no password at all; an "encrypted tar.gz" is always
wrapped in something else (GnuPG, OpenSSL, age, or a ZIP/7z with a password).

The extracted hash is compatible with the **hashcat / John the Ripper** format
and is saved next to the archive as `<archive>.hash`, so it can be moved to a
more powerful machine if needed. The `-m` numbers are hashcat's hash modes:
the value to pass to hashcat for that hash, e.g. `hashcat -m 13000 archive.rar.hash -a 3 ?l?l?l?l`.
John the Ripper recognizes the format by itself.

## PDF

The encryption is recognized from the document's encryption dictionary (the
Standard security handler, revisions R2-R6). A `$pdf$` hash from pdf2john or
from an earlier run (`<file>.pdf.hash`) can be given instead of the document.

- **No ZipCrypto-style attack exists for 128-bit RC4 or AES**: each object has
  its own key derived from the file key, so known plaintext does not help, and
  the password has to be guessed.
- **40-bit RC4 (R2)**: the file key has only 2^40 values, so trying all of them
  opens the document whatever the password: at most 7 minutes on an RTX 4070 Ti
  SUPER, resumable after Ctrl+C. It is the automatic attack for such files, as
  it always ends; a mask or dictionary given on the command line runs instead
  (`--key-search` asks for the key search explicitly). The key opens the file
  with `qpdf --password-is-hex-key --password=<key> --decrypt`.
- **R3/R4 shortcut**: an encrypted stream of the document is checked before
  /U (see the table above). It assumes the stream is standard zlib, as the PDF
  format requires; `--no-shortcuts` turns it off, and a run that found nothing
  says so.
- **An unlocked copy**: once the password (or the 40-bit key) is found,
  `<name>.unlocked.pdf` is written next to the document: decrypted, with no
  password and no restrictions.
- **Only an owner password**: when the document opens without a password, the
  restrictions (printing, copying, editing) need no password to remove, so the
  unlocked copy is written at once, with no search. `--owner-password` (or
  the button in the window) also looks for the owner password itself.
- **R5 (Acrobat 9)** checks a password with a single SHA-256, so guessing runs
  much faster than for R6, which replaced it.

## Usage

Start `unlockit.exe`, drop the file into the window and press **Start**. Or
drop the file onto `unlockit.exe`, or give it in a terminal:

```powershell
unlockit invoice.pdf
```

That is all. The encryption is recognized, the GPU is used, and the automatic
attack picks what to try. A found PDF password also leaves an unlocked copy
(`invoice.unlocked.pdf`) next to the file. Ctrl+C (or Stop) saves the
position: the same command goes on from there.

Run `unlockit --help` for every option.

## Performance (RTX 4070 Ti SUPER)

| Format | GPU, CUDA | GPU, OpenCL |
|---|---|---|
| RAR5 (KDF 2^15) | ~147 000 H/s | ~150 000 H/s |
| RAR 3.x/4.x `-hp` | ~189 000 H/s | ~198 000 H/s |
| RAR 3.x/4.x file (4 KB, stored) | ~188 000 H/s | ~198 000 H/s |
| ZIP AES-128/192/256 | ~10 800 000 H/s | ~11 200 000 H/s |
| ZipCrypto (deflate) | ~49 800 000 000 H/s | ~47 700 000 000 H/s |
| ZipCrypto (stored, 1 KB file) | ~38 500 000 000 H/s | ~37 700 000 000 H/s |
| ZipCrypto (stored, 64 KB file) | ~1 990 000 000 H/s | ~1 980 000 000 H/s |
| ZipCrypto (stored, 1 MB file) | ~120 000 000 H/s | ~120 000 000 H/s |
| 7z (KDF 2^19) | ~52 600 H/s | ~54 400 H/s |
| PDF R2 (RC4 40-bit) | ~2 400 000 000 H/s | ~2 390 000 000 H/s |
| PDF R2, every file key | ~2 630 000 000 H/s | ~2 620 000 000 H/s |
| PDF R3/R4 (RC4 128-bit), from the document | ~676 000 000 H/s | ~715 000 000 H/s |
| PDF R4 (AES-128), from the document | ~782 000 000 H/s | ~824 000 000 H/s |
| PDF R3/R4, from a `$pdf$` hash | ~125 000 000 H/s | ~126 000 000 H/s |
| PDF R5 (AES-256, Acrobat 9) | ~11 300 000 000 H/s | ~11 100 000 000 H/s |
| PDF R6 (AES-256, PDF 2.0) | ~261 000 H/s | ~266 000 H/s |

The default `--gpu-api auto` runs each format on the faster of the two.

PDF measured with `bench_all` on synthetic targets, each run lasting at
least 15 s (start-up included, so a long run is a few percent faster); the
file key search on the command line, its speed after 30 s.

A stored ZipCrypto file has no cheap early test: every 256th password passes
the check byte and needs the whole file decrypted for its CRC, so the speed
falls roughly in proportion to the size of the smallest encrypted file.

RAR and ZIP AES measured with `bench_all` (see below) on synthetic targets,
each run lasting at least 10 s so that start-up (GPU context, kernel build)
barely lowers the result; ZipCrypto and 7z on real archives (`-u`, 9 and 5
characters), the speed shown after 35 s.

## Building

```powershell
cargo build --release
# result: target\release\unlockit.exe
```

Running on the GPU needs only the graphics driver. AMD and Intel GPUs run on
OpenCL. An NVIDIA GPU can run on CUDA or OpenCL: a speed test of a fraction of
a second at the start picks the faster one for the archive's format (the two
compilers do better on different kernels), and OpenCL takes over if CUDA cannot
start. `--gpu-api cuda|opencl` picks one API.

The CUDA kernels are compiled while building, by NVIDIA's NVRTC library.
`.\scripts\cargo.cmd` fetches it once into `.tools\` of the repository (with
pip, nothing is installed outside the project) and runs cargo with it:

```powershell
.\scripts\cargo.cmd                  # cargo build --release, with CUDA
.\scripts\cargo.cmd test --release   # any cargo command
```

A plain `cargo build` also works: without NVRTC it builds without CUDA, and
NVIDIA GPUs run on OpenCL.

## Tests and benchmarks

```powershell
cargo test --release                                   # unit + end-to-end tests (CPU)
cargo test --release gpu_finds -- --ignored --test-threads=1   # GPU, incl. the multi-device path
$env:BENCH_GPU_ONLY=1; cargo test --release bench_all -- --ignored --nocapture   # GPU H/s for every format
$env:BENCH_ONLY="rar3"; cargo test --release bench_all -- --ignored --nocapture  # only some formats
```

The end-to-end tests build synthetic targets for every format with independent
reference code (the `pbkdf2`/`hmac` crates, the straightforward RAR 3.x KDF)
and require both the CPU and the GPU path to find the password.
