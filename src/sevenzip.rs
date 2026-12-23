// Author: Lechnio (https://github.com/Lechnio)
//! 7-Zip archives: reading the header (plain, compressed or encrypted) and
//! picking the encrypted stream that verifies a password most cheaply.

mod bcj2;
mod filters;
mod unpack;

use crate::archive::{Kind, Target, hex};
use filters::{Arch, Filter};
use std::io::{BufRead, Read, Write};
use std::path::Path;
use std::sync::Arc;
pub use unpack::{Bcj2, Stream, Tail, key_matches};

type R<T> = Result<T, String>;

pub const SIGNATURE: &[u8] = b"7z\xBC\xAF\x27\x1C";
const SIGNATURE_HEADER_LEN: u64 = 32;
const MAX_HEADER: u64 = 64 << 20;
/// Of a packed stream, at most this much is kept in memory; the rest is read
/// from the archive when a key gets that far (a multiple of the AES block).
const MAX_IN_MEMORY: u64 = 64 << 20;

#[cfg(not(test))]
fn in_memory_limit() -> u64 {
    MAX_IN_MEMORY
}

#[cfg(test)]
thread_local! {
    /// Lets a test send a small archive down the large-stream path.
    static IN_MEMORY: std::cell::Cell<u64> = const { std::cell::Cell::new(MAX_IN_MEMORY) };
}

#[cfg(test)]
fn in_memory_limit() -> u64 {
    IN_MEMORY.with(|c| c.get())
}

mod id {
    pub const END: u8 = 0x00;
    pub const HEADER: u8 = 0x01;
    pub const ARCHIVE_PROPERTIES: u8 = 0x02;
    pub const ADDITIONAL_STREAMS: u8 = 0x03;
    pub const MAIN_STREAMS: u8 = 0x04;
    pub const FILES: u8 = 0x05;
    pub const PACK_INFO: u8 = 0x06;
    pub const UNPACK_INFO: u8 = 0x07;
    pub const SUBSTREAMS: u8 = 0x08;
    pub const SIZE: u8 = 0x09;
    pub const CRC: u8 = 0x0A;
    pub const FOLDER: u8 = 0x0B;
    pub const CODERS_UNPACK_SIZE: u8 = 0x0C;
    pub const NUM_UNPACK_STREAM: u8 = 0x0D;
    pub const EMPTY_STREAM: u8 = 0x0E;
    pub const NAME: u8 = 0x11;
    pub const ENCODED_HEADER: u8 = 0x17;
}

const METHOD_AES: &[u8] = &[0x06, 0xF1, 0x07, 0x01];
const METHOD_COPY: &[u8] = &[0x00];
const METHOD_LZMA: &[u8] = &[0x03, 0x01, 0x01];
const METHOD_LZMA2: &[u8] = &[0x21];
const METHOD_DEFLATE: &[u8] = &[0x04, 0x01, 0x08];
const METHOD_DEFLATE64: &[u8] = &[0x04, 0x01, 0x09];
const METHOD_PPMD: &[u8] = &[0x03, 0x04, 0x01];
const METHOD_BZIP2: &[u8] = &[0x04, 0x02, 0x02];
const METHOD_BCJ2: &[u8] = &[0x03, 0x03, 0x01, 0x1B];

/// How the bytes behind the AES layer are encoded.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Codec {
    Copy,
    Lzma { props: [u8; 5] },
    Lzma2 { dict: u8 },
    Deflate,
    Deflate64,
    /// PPMd variant H; `props` = model order, then the memory size (u32 LE).
    Ppmd { props: [u8; 5] },
    Bzip2,
}

impl Codec {
    /// 7z2john / hashcat "data type" of the hash; hashcat has none for Deflate64.
    fn hash_type(self) -> Option<u8> {
        match self {
            Codec::Copy => Some(0),
            Codec::Lzma { .. } => Some(1),
            Codec::Lzma2 { .. } => Some(2),
            Codec::Ppmd { .. } => Some(3),
            Codec::Bzip2 => Some(6),
            Codec::Deflate => Some(7),
            Codec::Deflate64 => None,
        }
    }
    fn attributes(self) -> Vec<u8> {
        match self {
            Codec::Lzma { props } | Codec::Ppmd { props } => props.to_vec(),
            Codec::Lzma2 { dict } => vec![dict],
            Codec::Copy | Codec::Deflate | Codec::Deflate64 | Codec::Bzip2 => vec![],
        }
    }
}

/// An encrypted 7z folder (block) and how to recognise its correct decryption.
/// All its AES coders share one key (the same salt and cycles), each its own IV.
pub struct SevenZip {
    pub cycles: u8,
    pub salt: Vec<u8>,
    /// The stream the codec decodes; with BCJ2, the main one of its four.
    pub main: Stream,
    pub bcj2: Option<Box<Bcj2>>,
    /// Applied in this order to the output of the codec (or of BCJ2).
    pub filters: Vec<Filter>,
    /// CRC-32 of the first `crc_len` bytes of the folder's output. `None`: the
    /// archive stores none, then only an exact, error-free unpack is checked.
    pub crc: Option<u32>,
    pub crc_len: u64,
}

impl SevenZip {
    /// One stored (Copy) block of `size` bytes behind AES, as in hashcat's examples.
    #[cfg(test)]
    pub fn stored(cycles: u8, salt: Vec<u8>, iv: [u8; 16], data: Vec<u8>, size: u64, crc: u32) -> SevenZip {
        let main = Stream { iv: Some(iv), data, tail: None, aes_out: size, codec: Codec::Copy, decoded: size };
        SevenZip { cycles, salt, main, bcj2: None, filters: vec![], crc: Some(crc), crc_len: size }
    }

    /// The hashcat (-m 11600) / John the Ripper line: for AES -> codec only.
    pub(crate) fn hash(&self) -> Option<String> {
        let (crc, m) = (self.crc?, &self.main);
        let (iv, data_type) = (m.iv?, m.codec.hash_type()?);
        if self.bcj2.is_some() || !self.filters.is_empty() || m.tail.is_some() {
            return None;
        }
        let mut s = format!(
            "$7z${data_type}${}${}${}${}${}${crc}${}${}${}",
            self.cycles,
            self.salt.len(),
            hex(&self.salt),
            16,
            hex(&iv),
            m.data.len(),
            m.aes_out,
            hex(&m.data)
        );
        if m.codec != Codec::Copy {
            s += &format!("${}${}", self.crc_len, hex(&m.codec.attributes()));
        }
        Some(s)
    }
}

// ------------------------------------------------------------------ reading

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn byte(&mut self) -> R<u8> {
        let v = *self.b.get(self.pos).ok_or("corrupted 7z header")?;
        self.pos += 1;
        Ok(v)
    }
    fn bytes(&mut self, n: usize) -> R<&[u8]> {
        let s = self.b.get(self.pos..self.pos + n).ok_or("corrupted 7z header")?;
        self.pos += n;
        Ok(s)
    }
    fn u32le(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    /// 7z's variable-length number: the leading 1-bits of the first byte count the extra bytes.
    fn number(&mut self) -> R<u64> {
        let first = self.byte()?;
        let mut value = 0u64;
        for i in 0..8 {
            let mask = 0x80u8 >> i;
            if first & mask == 0 {
                return Ok(value | (((first & mask.wrapping_sub(1)) as u64) << (8 * i)));
            }
            value |= (self.byte()? as u64) << (8 * i);
        }
        Ok(value)
    }
    fn size(&mut self) -> R<usize> {
        usize::try_from(self.number()?).map_err(|_| "corrupted 7z header".into())
    }
    fn expect(&mut self, want: u8) -> R<()> {
        if self.byte()? == want { Ok(()) } else { Err("unexpected 7z header structure".into()) }
    }
    fn bits(&mut self, n: usize) -> R<Vec<bool>> {
        let bytes = self.bytes(n.div_ceil(8))?;
        Ok((0..n).map(|i| bytes[i / 8] & (0x80 >> (i % 8)) != 0).collect())
    }
    /// A digest list: an "all defined" flag or a bit vector, then the CRCs.
    fn digests(&mut self, n: usize) -> R<Vec<Option<u32>>> {
        let defined = if self.byte()? != 0 { vec![true; n] } else { self.bits(n)? };
        defined.into_iter().map(|d| if d { self.u32le().map(Some) } else { Ok(None) }).collect()
    }
}

struct Coder {
    method: Vec<u8>,
    props: Vec<u8>,
    inputs: usize,
    outputs: usize,
}

#[derive(Default)]
struct Folder {
    coders: Vec<Coder>,
    /// (coder input stream, coder output stream feeding it)
    bind_pairs: Vec<(usize, usize)>,
    /// The coder input stream each of the folder's pack streams feeds.
    packed: Vec<usize>,
    /// One size per coder output stream, in coder order.
    unpack_sizes: Vec<u64>,
    crc: Option<u32>,
}

#[derive(Default)]
struct Streams {
    pack_pos: u64,
    pack_sizes: Vec<u64>,
    folders: Vec<Folder>,
    /// Per folder: the files it holds, as (size, CRC).
    files: Vec<Vec<(u64, Option<u32>)>>,
}

impl Streams {
    fn read(c: &mut Cursor) -> R<Streams> {
        let mut s = Streams::default();
        loop {
            match c.byte()? {
                id::END => break,
                id::PACK_INFO => s.read_pack_info(c)?,
                id::UNPACK_INFO => s.read_unpack_info(c)?,
                id::SUBSTREAMS => s.read_substreams(c)?,
                _ => return Err("unsupported 7z stream information".into()),
            }
        }
        if s.files.is_empty() {
            s.files = s.folders.iter().map(|f| vec![(f.output_size(), f.crc)]).collect();
        }
        Ok(s)
    }

    fn read_pack_info(&mut self, c: &mut Cursor) -> R<()> {
        self.pack_pos = c.number()?;
        let n = c.size()?;
        loop {
            match c.byte()? {
                id::END => return Ok(()),
                id::SIZE => self.pack_sizes = (0..n).map(|_| c.number()).collect::<R<_>>()?,
                id::CRC => drop(c.digests(n)?),
                _ => return Err("unsupported 7z pack information".into()),
            }
        }
    }

    fn read_unpack_info(&mut self, c: &mut Cursor) -> R<()> {
        c.expect(id::FOLDER)?;
        let n = c.size()?;
        if c.byte()? != 0 {
            return Err("7z folders stored outside the header are not supported".into());
        }
        self.folders = (0..n).map(|_| Folder::read(c)).collect::<R<_>>()?;
        c.expect(id::CODERS_UNPACK_SIZE)?;
        for f in &mut self.folders {
            let outputs = f.coders.iter().map(|c| c.outputs).sum::<usize>();
            f.unpack_sizes = (0..outputs).map(|_| c.number()).collect::<R<_>>()?;
        }
        loop {
            match c.byte()? {
                id::END => return Ok(()),
                id::CRC => {
                    for (f, crc) in self.folders.iter_mut().zip(c.digests(n)?) {
                        f.crc = crc;
                    }
                }
                _ => return Err("unsupported 7z unpack information".into()),
            }
        }
    }

    fn read_substreams(&mut self, c: &mut Cursor) -> R<()> {
        let mut counts = vec![1usize; self.folders.len()];
        let mut sizes: Vec<Vec<u64>> = self.folders.iter().map(|f| vec![f.output_size()]).collect();
        let mut id = c.byte()?;
        if id == id::NUM_UNPACK_STREAM {
            counts = (0..self.folders.len()).map(|_| c.size()).collect::<R<_>>()?;
            id = c.byte()?;
        }
        if id == id::SIZE {
            for (i, f) in self.folders.iter().enumerate() {
                let mut list: Vec<u64> = (1..counts[i]).map(|_| c.number()).collect::<R<_>>()?;
                let rest = f.output_size().saturating_sub(list.iter().sum());
                if counts[i] > 0 {
                    list.push(rest);
                }
                sizes[i] = list;
            }
            id = c.byte()?;
        } else {
            for (i, f) in self.folders.iter().enumerate() {
                sizes[i] = if counts[i] == 1 { vec![f.output_size()] } else { vec![] };
            }
        }
        // CRCs are listed only for streams not already covered by their folder's CRC.
        let mut crcs: Vec<Vec<Option<u32>>> = self
            .folders
            .iter()
            .zip(&counts)
            .map(|(f, &n)| if n == 1 && f.crc.is_some() { vec![f.crc] } else { vec![None; n] })
            .collect();
        if id == id::CRC {
            let missing: usize = self.folders.iter().zip(&counts).filter(|(f, n)| !(**n == 1 && f.crc.is_some())).map(|(_, n)| n).sum();
            let mut listed = c.digests(missing)?.into_iter();
            for (i, f) in self.folders.iter().enumerate() {
                if !(counts[i] == 1 && f.crc.is_some()) {
                    for slot in crcs[i].iter_mut() {
                        *slot = listed.next().flatten();
                    }
                }
            }
            id = c.byte()?;
        }
        if id != id::END {
            return Err("unsupported 7z substream information".into());
        }
        self.files = sizes.into_iter().zip(crcs).map(|(s, c)| s.into_iter().zip(c).collect()).collect();
        Ok(())
    }

    /// File offset (from the archive's start) and size of each pack stream, per folder.
    fn pack_streams(&self) -> Vec<Vec<(u64, u64)>> {
        let mut at = SIGNATURE_HEADER_LEN + self.pack_pos;
        let mut sizes = self.pack_sizes.iter();
        let mut stream = |_| {
            let size = sizes.next().copied().unwrap_or(0);
            at += size;
            (at - size, size)
        };
        self.folders.iter().map(|f| f.packed.iter().map(&mut stream).collect()).collect()
    }
}

/// Where a coder's input comes from: a pack stream, or another coder (with its inputs).
enum Node {
    Pack(usize),
    Coder(usize, Vec<Node>),
}

impl Folder {
    fn read(c: &mut Cursor) -> R<Folder> {
        let n = c.size()?;
        let mut coders = vec![];
        for _ in 0..n {
            let flags = c.byte()?;
            let method = c.bytes((flags & 0x0F) as usize)?.to_vec();
            let (inputs, outputs) = if flags & 0x10 != 0 { (c.size()?, c.size()?) } else { (1, 1) };
            let props = if flags & 0x20 != 0 {
                let len = c.size()?;
                c.bytes(len)?.to_vec()
            } else {
                vec![]
            };
            coders.push(Coder { method, props, inputs, outputs });
        }
        let outputs: usize = coders.iter().map(|c| c.outputs).sum();
        let inputs: usize = coders.iter().map(|c| c.inputs).sum();
        let bind_pairs = (1..outputs).map(|_| Ok((c.size()?, c.size()?))).collect::<R<Vec<_>>>()?;
        let pack_streams = (inputs + 1).checked_sub(outputs).ok_or("corrupted 7z folder")?;
        let packed = if pack_streams == 1 {
            vec![(0..inputs).find(|i| !bind_pairs.iter().any(|&(b, _)| b == *i)).ok_or("corrupted 7z folder")?]
        } else {
            (0..pack_streams).map(|_| c.size()).collect::<R<_>>()?
        };
        Ok(Folder { coders, bind_pairs, packed, ..Folder::default() })
    }

    fn first_input(&self, coder: usize) -> usize {
        self.coders[..coder].iter().map(|c| c.inputs).sum()
    }

    fn first_output(&self, coder: usize) -> usize {
        self.coders[..coder].iter().map(|c| c.outputs).sum()
    }

    /// The folder's final output: the one output stream no other coder reads.
    fn main_output(&self) -> Option<usize> {
        (0..self.unpack_sizes.len()).find(|o| !self.bind_pairs.iter().any(|&(_, b)| b == *o))
    }

    fn output_size(&self) -> u64 {
        self.main_output().and_then(|o| self.unpack_sizes.get(o)).copied().unwrap_or(0)
    }

    /// Output size of a one-output coder.
    fn size_of(&self, coder: usize) -> Option<u64> {
        self.unpack_sizes.get(self.first_output(coder)).copied()
    }

    /// The coder graph, from the final output back to the pack streams; only
    /// coders with one output stream (all that 7-Zip's decoders have).
    fn tree(&self) -> Option<Node> {
        self.node(self.main_output()?, 0)
    }

    fn node(&self, output: usize, depth: usize) -> Option<Node> {
        if depth > self.coders.len() {
            return None;
        }
        let c = (0..self.coders.len()).find(|&c| (self.first_output(c)..self.first_output(c) + self.coders[c].outputs).contains(&output))?;
        if self.coders[c].outputs != 1 {
            return None;
        }
        let first = self.first_input(c);
        let inputs = (first..first + self.coders[c].inputs)
            .map(|i| match self.bind_pairs.iter().find(|&&(input, _)| input == i) {
                Some(&(_, o)) => self.node(o, depth + 1),
                None => self.packed.iter().position(|&p| p == i).map(Node::Pack),
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Node::Coder(c, inputs))
    }

    fn is_encrypted(&self) -> bool {
        self.coders.iter().any(|c| c.method == METHOD_AES)
    }

    /// The coders in decoding order, e.g. "AES-256 -> LZMA -> BCJ".
    fn method_names(&self) -> String {
        match self.tree() {
            Some(t) => self.describe(&t),
            None => self.coders.iter().map(method_name).collect::<Vec<_>>().join(", "),
        }
    }

    fn describe(&self, n: &Node) -> String {
        let Node::Coder(c, inputs) = n else { return "packed".into() };
        let name = method_name(&self.coders[*c]);
        match inputs.as_slice() {
            [Node::Pack(_)] => name,
            [one] => format!("{} -> {name}", self.describe(one)),
            many => format!("[{}] -> {name}", many.iter().map(|i| self.describe(i)).collect::<Vec<_>>().join(", ")),
        }
    }
}

fn method_name(c: &Coder) -> String {
    let name = match c.method.as_slice() {
        METHOD_AES => "AES-256",
        METHOD_COPY => "Copy",
        METHOD_LZMA => "LZMA",
        METHOD_LZMA2 => "LZMA2",
        METHOD_DEFLATE => "Deflate",
        METHOD_DEFLATE64 => "Deflate64",
        METHOD_PPMD => "PPMd",
        METHOD_BZIP2 => "BZip2",
        METHOD_BCJ2 => "BCJ2",
        [0x0B] => "RISCV",
        [0x04, 0xF7, 0x11, 0x01] => "Zstandard",
        [0x04, 0xF7, 0x11, 0x02] => "Brotli",
        [0x04, 0xF7, 0x11, 0x04] => "LZ4",
        [0x06, 0xF1, ..] => "unknown cipher",
        _ => return filter_of(c).map_or_else(|| format!("unknown method {}", hex(&c.method)), |f| f.name().into()),
    };
    name.into()
}

fn codec_of(coder: &Coder) -> Option<Codec> {
    match coder.method.as_slice() {
        METHOD_COPY => Some(Codec::Copy),
        METHOD_LZMA => Some(Codec::Lzma { props: coder.props.get(..5)?.try_into().ok()? }),
        METHOD_LZMA2 => Some(Codec::Lzma2 { dict: *coder.props.first()? }),
        METHOD_DEFLATE => Some(Codec::Deflate),
        METHOD_DEFLATE64 => Some(Codec::Deflate64),
        METHOD_PPMD => Some(Codec::Ppmd { props: coder.props.get(..5)?.try_into().ok()? }),
        METHOD_BZIP2 => Some(Codec::Bzip2),
        _ => None,
    }
}

/// The filters 7-Zip can put after the compression (long and short method ids).
fn filter_of(coder: &Coder) -> Option<Filter> {
    let arch = match coder.method.as_slice() {
        [0x03] => return Some(Filter::Delta { distance: *coder.props.first().unwrap_or(&0) as usize + 1 }),
        [0x02, 0x03, 0x02] => return Some(Filter::Swap(2)),
        [0x02, 0x03, 0x04] => return Some(Filter::Swap(4)),
        [0x03, 0x03, 0x01, 0x03] | [0x04] => Arch::X86,
        [0x03, 0x03, 0x02, 0x05] | [0x05] => Arch::Ppc,
        [0x03, 0x03, 0x04, 0x01] | [0x06] => Arch::Ia64,
        [0x03, 0x03, 0x05, 0x01] | [0x07] => Arch::Arm,
        [0x03, 0x03, 0x07, 0x01] | [0x08] => Arch::Armt,
        [0x03, 0x03, 0x08, 0x05] | [0x09] => Arch::Sparc,
        [0x0A] => Arch::Arm64,
        _ => return None,
    };
    // an optional start address
    let start = match coder.props.as_slice() {
        [] => 0,
        p => u32::from_le_bytes(p.try_into().ok()?),
    };
    Some(Filter::Branch { arch, start })
}

// ------------------------------------------------------------------ decoding

/// Decodes `codec` from `input` into `out`; `decoded` is the codec's output size.
pub fn decode(codec: Codec, input: &mut impl BufRead, decoded: u64, out: &mut impl Write) -> std::io::Result<()> {
    let to_io = |e: lzma_rs::error::Error| std::io::Error::other(format!("{e:?}"));
    match codec {
        Codec::Copy => {
            std::io::copy(&mut input.take(decoded), out)?;
            Ok(())
        }
        Codec::Lzma { props } => {
            let options = lzma_rs::decompress::Options {
                unpacked_size: lzma_rs::decompress::UnpackedSize::UseProvided(Some(decoded)),
                ..Default::default()
            };
            lzma_rs::lzma_decompress_with_options(&mut (&props[..]).chain(input), out, &options).map_err(to_io)
        }
        Codec::Lzma2 { .. } => lzma_rs::lzma2_decompress(input, out).map_err(to_io),
        Codec::Deflate => {
            std::io::copy(&mut flate2::bufread::DeflateDecoder::new(input).take(decoded), out)?;
            Ok(())
        }
        Codec::Deflate64 => {
            std::io::copy(&mut deflate64::Deflate64Decoder::with_buffer(input).take(decoded), out)?;
            Ok(())
        }
        Codec::Ppmd { props } => {
            let mem = u32::from_le_bytes(props[1..].try_into().unwrap());
            let decoder = ppmd_rust::Ppmd7Decoder::new(input, props[0] as u32, mem).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
            // a PPMd stream has no end marker here: the known size bounds it
            std::io::copy(&mut decoder.take(decoded), out)?;
            Ok(())
        }
        Codec::Bzip2 => {
            std::io::copy(&mut bzip2::bufread::BzDecoder::new(input).take(decoded), out)?;
            Ok(())
        }
    }
}

// ------------------------------------------------------------------ analysis

/// How one pack stream decodes: [AES ->] [codec].
struct Part {
    pack: usize,
    aes: Option<Vec<u8>>,
    aes_out: u64,
    codec: Codec,
    decoded: u64,
}

/// A folder the check can unpack: [BCJ2 of four parts | one part] -> filters.
struct Plan {
    main: Part,
    /// The call, jump and range-coder parts, and BCJ2's output size.
    bcj2: Option<([Part; 3], u64)>,
    filters: Vec<Filter>,
}

impl Plan {
    fn parts(&self) -> impl Iterator<Item = &Part> {
        std::iter::once(&self.main).chain(self.bcj2.iter().flat_map(|(p, _)| p.iter()))
    }
}

fn part(f: &Folder, n: &Node, packs: &[(u64, u64)]) -> Option<Part> {
    let (c, size, inputs) = match n {
        Node::Pack(p) => {
            let size = packs.get(*p)?.1;
            return Some(Part { pack: *p, aes: None, aes_out: size, codec: Codec::Copy, decoded: size });
        }
        Node::Coder(c, inputs) => (&f.coders[*c], f.size_of(*c)?, inputs),
    };
    match inputs.as_slice() {
        [Node::Pack(p)] if c.method == METHOD_AES => Some(Part { pack: *p, aes: Some(c.props.clone()), aes_out: size, codec: Codec::Copy, decoded: size }),
        [inner] => {
            let codec = codec_of(c)?;
            let mut part = part(f, inner, packs)?;
            // one codec per stream
            (part.codec == Codec::Copy).then(|| {
                part.codec = codec;
                part.decoded = size;
                part
            })
        }
        _ => None,
    }
}

fn plan(f: &Folder, packs: &[(u64, u64)]) -> Option<Plan> {
    let mut node = f.tree()?;
    let mut filters = vec![];
    while let Node::Coder(c, inputs) = &node
        && inputs.len() == 1
        && let Some(filter) = filter_of(&f.coders[*c])
    {
        filters.push(filter);
        let Node::Coder(_, mut inputs) = node else { unreachable!() };
        node = inputs.pop().unwrap();
    }
    filters.reverse();
    let (main, bcj2) = match &node {
        Node::Coder(c, inputs) if f.coders[*c].method == METHOD_BCJ2 => {
            let parts: Vec<Part> = inputs.iter().map(|n| part(f, n, packs)).collect::<Option<_>>()?;
            let [main, call, jump, rc]: [Part; 4] = parts.try_into().ok()?;
            (main, Some(([call, jump, rc], f.size_of(*c)?)))
        }
        n => (part(f, n, packs)?, None),
    };
    Some(Plan { main, bcj2, filters })
}

/// (cycles, salt, iv) from the 7zAES coder properties.
fn aes_params(p: &[u8]) -> R<(u8, Vec<u8>, [u8; 16])> {
    let b0 = *p.first().ok_or("missing 7z AES properties")?;
    let cycles = b0 & 0x3F;
    let mut iv = [0u8; 16];
    if b0 & 0xC0 == 0 {
        return Ok((cycles, vec![], iv));
    }
    let b1 = *p.get(1).ok_or("corrupted 7z AES properties")?;
    let salt_len = ((b0 >> 7) & 1) as usize + (b1 >> 4) as usize;
    let iv_len = ((b0 >> 6) & 1) as usize + (b1 & 0x0F) as usize;
    let salt = p.get(2..2 + salt_len).ok_or("corrupted 7z AES properties")?.to_vec();
    iv[..iv_len].copy_from_slice(p.get(2 + salt_len..2 + salt_len + iv_len).ok_or("corrupted 7z AES properties")?);
    Ok((cycles, salt, iv))
}

type ReadAt<'a> = dyn FnMut(u64, usize) -> R<Vec<u8>> + 'a;

/// `path`: the archive, opened again for a stream too large to keep in memory.
pub fn analyze(read_at: &mut ReadAt, start: u64, path: &Path) -> R<Target> {
    let sh = read_at(start, SIGNATURE_HEADER_LEN as usize)?;
    let next_off = u64::from_le_bytes(sh[12..20].try_into().unwrap());
    let next_len = u64::from_le_bytes(sh[20..28].try_into().unwrap());
    if next_len == 0 || next_len > MAX_HEADER {
        return Err("corrupted 7z header".into());
    }
    let header = read_at(start + SIGNATURE_HEADER_LEN + next_off, next_len as usize)?;
    let base = start;
    let mut c = Cursor { b: &header, pos: 0 };

    match c.byte()? {
        id::HEADER => from_header(&header[1..], read_at, base, path),
        id::ENCODED_HEADER => {
            let streams = Streams::read(&mut c)?;
            let folder = streams.folders.first().ok_or("corrupted 7z header")?;
            let packs = &streams.pack_streams()[0];
            if folder.is_encrypted() {
                let mut t = target_from(folder, &streams.files[0], read_at, base, packs, path)?;
                t.details.insert(0, "Scope       : headers and file names encrypted (-mhe)".into());
                return Ok(t);
            }
            // compressed, not encrypted: unpack it and read the real header
            let chain = folder.coders.first().and_then(codec_of).ok_or("unsupported 7z header compression")?;
            let &(offset, size) = packs.first().ok_or("corrupted 7z header")?;
            let packed = read_at(base + offset, size as usize)?;
            let mut plain = vec![];
            decode(chain, &mut &packed[..], folder.output_size(), &mut plain).map_err(|e| format!("cannot unpack the 7z header: {e}"))?;
            if plain.first() != Some(&id::HEADER) {
                return Err("corrupted 7z header".into());
            }
            from_header(&plain[1..], read_at, base, path)
        }
        _ => Err("corrupted 7z header".into()),
    }
}

fn from_header(h: &[u8], read_at: &mut ReadAt, base: u64, path: &Path) -> R<Target> {
    let mut c = Cursor { b: h, pos: 0 };
    let mut streams = Streams::default();
    let mut names: Vec<String> = vec![];
    let mut empty: Vec<bool> = vec![];
    loop {
        match c.byte()? {
            id::END => break,
            id::ARCHIVE_PROPERTIES => skip_properties(&mut c)?,
            id::ADDITIONAL_STREAMS => drop(Streams::read(&mut c)?),
            id::MAIN_STREAMS => streams = Streams::read(&mut c)?,
            id::FILES => (names, empty) = read_files(&mut c)?,
            _ => return Err("unsupported 7z header".into()),
        }
    }
    let with_data: Vec<&String> = names.iter().zip(empty.iter().chain(std::iter::repeat(&false))).filter(|(_, e)| !**e).map(|(n, _)| n).collect();

    // the cheapest encrypted folder that can be checked, best one with a CRC
    let packs = streams.pack_streams();
    let mut first_file = 0;
    let mut best: Option<((bool, u64), usize, usize)> = None;
    for (i, f) in streams.folders.iter().enumerate() {
        let files = streams.files.get(i).map(|v| v.as_slice()).unwrap_or_default();
        if f.is_encrypted() && plan(f, &packs[i]).is_some() {
            let no_crc = f.crc.is_none() && files.first().is_none_or(|&(_, crc)| crc.is_none());
            let cost = (no_crc, packs[i].iter().map(|p| p.1).sum());
            if best.is_none_or(|(b, ..)| cost < b) {
                best = Some((cost, i, first_file));
            }
        }
        first_file += files.len();
    }

    let Some((_, i, file)) = best else {
        if streams.folders.iter().any(|f| f.is_encrypted()) {
            let mut t = Target::new("7z", "7-Zip AES-256");
            let chains: Vec<String> = streams.folders.iter().filter(|f| f.is_encrypted()).map(|f| f.method_names()).collect();
            t.details.push(format!("Coders      : {}", chains.join(", ")));
            t.note = Some("this 7z coder chain is not supported".into());
            return Ok(t);
        }
        return Ok(Target::plain("7z"));
    };
    let mut t = target_from(&streams.folders[i], &streams.files[i], read_at, base, &packs[i], path)?;
    t.details.insert(0, "Scope       : only file contents encrypted (names in clear)".into());
    if let Some(name) = with_data.get(file) {
        let others = streams.files[i].len().saturating_sub(1);
        let block = if others > 0 { format!(" (+{others} more in this block)") } else { String::new() };
        t.details.insert(1, format!("Test file   : {name}{block}, {} files in the archive", with_data.len()));
    }
    Ok(t)
}

/// `packs`: the folder's pack streams, offsets relative to `base`.
fn target_from(folder: &Folder, files: &[(u64, Option<u32>)], read_at: &mut ReadAt, base: u64, packs: &[(u64, u64)], path: &Path) -> R<Target> {
    let mut t = Target::new("7z", "7-Zip AES-256 (CBC), key: SHA-256 × 2^cycles");
    t.details.push(format!("Coders      : {}", folder.method_names()));
    let Some(plan) = plan(folder, packs) else {
        t.note = Some("this 7z coder chain is not supported".into());
        return Ok(t);
    };
    // one key for the whole folder: every AES coder with the same salt and cycles
    let keys = plan.parts().filter_map(|p| p.aes.as_deref()).map(aes_params).collect::<R<Vec<_>>>()?;
    let Some((cycles, salt, _)) = keys.first().cloned() else {
        t.note = Some("this 7z coder chain is not supported".into());
        return Ok(t);
    };
    if keys.iter().any(|(c, s, _)| (*c, s) != (cycles, &salt)) {
        t.note = Some("the AES coders of this 7z block use different keys - not supported".into());
        return Ok(t);
    }
    let mut file = None;
    let mut stream = |p: &Part| -> R<Stream> {
        let (offset, size) = *packs.get(p.pack).ok_or("corrupted 7z header")?;
        let offset = base + offset;
        let keep = size.min(in_memory_limit());
        let data = read_at(offset, keep as usize)?;
        let tail = if keep < size {
            if file.is_none() {
                file = Some(Arc::new(std::fs::File::open(path).map_err(|e| format!("cannot open file: {e}"))?));
            }
            let end = read_at(offset + size - 32, 32)?.try_into().unwrap();
            Some(Tail { file: file.clone().unwrap(), offset: offset + keep, len: size - keep, end })
        } else {
            None
        };
        let iv = p.aes.as_deref().map(aes_params).transpose()?.map(|k| k.2);
        Ok(Stream { iv, data, tail, aes_out: p.aes_out, codec: p.codec, decoded: p.decoded })
    };
    let main = stream(&plan.main)?;
    let bcj2 = match &plan.bcj2 {
        Some((sides, size)) => Some(Box::new(Bcj2 { sides: [stream(&sides[0])?, stream(&sides[1])?, stream(&sides[2])?], size: *size })),
        None => None,
    };
    let out = folder.output_size();
    let (crc, crc_len) = match (folder.crc, files.first()) {
        (Some(crc), _) => (Some(crc), out),
        (None, Some(&(len, Some(crc)))) => (Some(crc), len),
        _ => (None, out),
    };
    let sz = SevenZip { cycles, salt, main, bcj2, filters: plan.filters, crc, crc_len };
    let packed: u64 = packs.iter().map(|p| p.1).sum();
    t.method = format!("7-Zip AES-256 (CBC), key: SHA-256 × 2^{cycles} = {}", crate::log::num(1u128 << cycles));
    t.details.push(format!("Test block  : {packed} B encrypted, {out} B decoded"));
    if !sz.salt.is_empty() {
        t.details.push(format!("Salt        : {}", hex(&sz.salt)));
    }
    if let Some(iv) = sz.main.iv {
        t.details.push(format!("IV          : {}", hex(&iv)));
    }
    match sz.crc {
        Some(crc) => t.details.push(format!("CRC32       : {crc:08x} (of the first {} B)", sz.crc_len)),
        None => t.note = Some("this 7z block stores no CRC, so matches are checked by an exact unpack only and reported as possible passwords".into()),
    }
    t.hash = sz.hash();
    t.hashcat_mode = t.hash.as_ref().map(|_| 11600);
    t.kind = Some(Kind::SevenZip(Box::new(sz)));
    Ok(t)
}

fn skip_properties(c: &mut Cursor) -> R<()> {
    loop {
        if c.byte()? == id::END {
            return Ok(());
        }
        let len = c.size()?;
        c.bytes(len)?;
    }
}

/// File names, and which files have no data stream.
fn read_files(c: &mut Cursor) -> R<(Vec<String>, Vec<bool>)> {
    let n = c.size()?;
    let (mut names, mut empty) = (vec![], vec![false; n]);
    loop {
        let prop = c.byte()?;
        if prop == id::END {
            return Ok((names, empty));
        }
        let len = c.size()?;
        let body = c.bytes(len)?;
        match prop {
            id::NAME if body.first() == Some(&0) => {
                let units: Vec<u16> = body[1..].as_chunks::<2>().0.iter().map(|&p| u16::from_le_bytes(p)).collect();
                names = units.split(|&u| u == 0).take(n).map(String::from_utf16_lossy).collect();
            }
            id::EMPTY_STREAM => empty = Cursor { b: body, pos: 0 }.bits(n)?,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(codec: Codec, packed: Vec<u8>, plain: &[u8]) {
        let mut out = vec![];
        decode(codec, &mut &packed[..], plain.len() as u64, &mut out).unwrap();
        assert_eq!(out, plain, "{codec:?}");
    }

    #[test]
    fn every_codec_decodes() {
        let plain: Vec<u8> = b"unlockit 7z codec test, ".iter().cycle().take(5000).copied().collect();
        roundtrip(Codec::Copy, plain.clone(), &plain);

        let mut lzma = vec![];
        lzma_rs::lzma_compress(&mut &plain[..], &mut lzma).unwrap();
        // .lzma file = 5 property bytes + 8-byte size + the raw stream 7z stores
        roundtrip(Codec::Lzma { props: lzma[..5].try_into().unwrap() }, lzma[13..].to_vec(), &plain);

        let mut lzma2 = vec![];
        lzma_rs::lzma2_compress(&mut &plain[..], &mut lzma2).unwrap();
        roundtrip(Codec::Lzma2 { dict: 16 }, lzma2, &plain);

        let mut deflate = flate2::write::DeflateEncoder::new(vec![], flate2::Compression::default());
        deflate.write_all(&plain).unwrap();
        roundtrip(Codec::Deflate, deflate.finish().unwrap(), &plain);

        let (order, mem) = (6u32, 1u32 << 20);
        let mut ppmd = ppmd_rust::Ppmd7Encoder::new(vec![], order, mem).unwrap();
        ppmd.write_all(&plain).unwrap();
        let mut props = [order as u8, 0, 0, 0, 0];
        props[1..].copy_from_slice(&mem.to_le_bytes());
        roundtrip(Codec::Ppmd { props }, ppmd.finish(false).unwrap(), &plain);

        let mut bz = bzip2::write::BzEncoder::new(vec![], bzip2::Compression::default());
        bz.write_all(&plain).unwrap();
        roundtrip(Codec::Bzip2, bz.finish().unwrap(), &plain);
    }

    // Archives made by 7-Zip 21.01 from synthetic machine-code-like bytes
    // (branches of every CPU the filters know), password "dcba", e.g.
    // 7z a -pdcba -m0=ARM -m1=LZMA:d16 arm.7z code.bin
    // BCJ2: -m0=BCJ2 -m1=LZMA:d16 -m2=LZMA:d16 -m3=LZMA:d16 -mb0:1 -mb0s1:2 -mb0s2:3
    // (bcj2_solid: LZMA2 main stream, two files, so only the first one's CRC is checked);
    // Delta: -m0=Delta:4 -m1=LZMA2:d16; deflate64: -m0=Deflate64 on 72 KB of repeats.
    const FIXTURES: [(&str, &str); 11] = [
        ("bcj.7z", "AES-256 -> LZMA -> BCJ"),
        ("arm.7z", "AES-256 -> LZMA -> ARM"),
        ("armt.7z", "AES-256 -> LZMA -> ARMT"),
        ("ppc.7z", "AES-256 -> LZMA -> PPC"),
        ("sparc.7z", "AES-256 -> LZMA -> SPARC"),
        ("ia64.7z", "AES-256 -> LZMA -> IA64"),
        ("swap4.7z", "AES-256 -> LZMA -> Swap4"),
        ("delta.7z", "AES-256 -> LZMA2 -> Delta"),
        ("bcj2.7z", "[AES-256 -> LZMA, AES-256 -> LZMA, AES-256 -> LZMA, AES-256] -> BCJ2"),
        ("bcj2_solid.7z", "[AES-256 -> LZMA2, AES-256 -> LZMA, AES-256 -> LZMA, AES-256] -> BCJ2"),
        ("deflate64.7z", "AES-256 -> Deflate64"),
    ];

    fn fixture(name: &str) -> Target {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/7z").join(name);
        crate::archive::analyze(&path, crate::archive::Options { trust_extensions: true }).unwrap()
    }

    fn sevenzip(t: &Target) -> &SevenZip {
        match &t.kind {
            Some(Kind::SevenZip(sz)) => sz,
            _ => panic!("not a 7z target: {:?}", t.note),
        }
    }

    #[test]
    fn filtered_7zip_blocks_are_checked_by_their_crc() {
        for (name, coders) in FIXTURES {
            let t = fixture(name);
            assert!(t.details.iter().any(|d| d.ends_with(coders)), "{name}: {:?}", t.details);
            assert_eq!(t.note, None, "{name}");
            let kind = t.kind.as_ref().unwrap();
            assert!(sevenzip(&t).crc.is_some() && crate::check::match_is_conclusive(kind), "{name}");
            assert!(crate::check::check(kind, b"dcba"), "{name}");
            assert!(!crate::check::check(kind, b"dcbb"), "{name}");
        }
        // solid: the first file (6016 B) of the 7516 B block is enough
        assert_eq!(sevenzip(&fixture("bcj2_solid.7z")).crc_len, 6016);
    }

    /// The fixtures exercise the filters: without them the CRC fails.
    #[test]
    fn fixtures_need_their_filters() {
        for (name, _) in &FIXTURES[..8] {
            let Some(Kind::SevenZip(mut sz)) = fixture(name).kind else { panic!("{name}") };
            let key = crate::kdf::sevenzip_kdf(b"dcba", &sz.salt, sz.cycles);
            assert!(key_matches(&sz, &key), "{name}");
            assert_eq!(sz.filters.len(), 1, "{name}");
            sz.filters.clear();
            assert!(!key_matches(&sz, &key), "{name}");
        }
    }

    #[test]
    fn large_streams_are_read_from_the_archive() {
        IN_MEMORY.with(|c| c.set(64));
        for name in ["bcj.7z", "bcj2.7z", "deflate64.7z"] {
            let t = fixture(name);
            let sz = sevenzip(&t);
            assert!(sz.main.tail.is_some() && sz.main.data.len() == 64, "{name}");
            assert!(t.hash.is_none());
            let kind = t.kind.as_ref().unwrap();
            assert!(crate::check::check(kind, b"dcba"), "{name}");
            assert!(!crate::check::check(kind, b"dcbb"), "{name}");
        }
        IN_MEMORY.with(|c| c.set(MAX_IN_MEMORY));
    }

    /// The GPU derives the keys, the CPU confirms them through the filters.
    #[test]
    #[ignore]
    fn gpu_finds_7z_behind_filters() {
        use crate::state::{Control, Outcome};
        let mask = crate::candidates::Mask { charset: b"abcd".to_vec(), min: 1, max: 4 };
        let apis: Vec<_> = [crate::gpu::Api::Cuda, crate::gpu::Api::Opencl].into_iter().filter(|&a| crate::gpu::available(a)).collect();
        assert!(!apis.is_empty(), "no GPU API available");
        for api in apis {
            for name in ["bcj.7z", "bcj2_solid.7z", "deflate64.7z"] {
                let t = fixture(name);
                let kind = t.kind.as_ref().unwrap();
                assert_eq!(crate::gpu::unsupported_reason(kind, &mask), None, "{name}");
                match crate::gpu::run_mask(kind, &mask, api, &Control::default(), None).unwrap() {
                    Outcome::Found(pw) => assert_eq!(pw, "dcba", "{api:?} {name}"),
                    _ => panic!("{api:?} {name}: not found"),
                }
            }
        }
    }
}
