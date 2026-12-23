// Author: Lechnio (https://github.com/Lechnio)
//! 7-Zip archives: reading the header (plain, compressed or encrypted) and
//! picking the encrypted stream that verifies a password most cheaply.

use crate::archive::{Kind, Target, hex};
use std::io::{BufRead, Read, Write};

type R<T> = Result<T, String>;

pub const SIGNATURE: &[u8] = b"7z\xBC\xAF\x27\x1C";
const SIGNATURE_HEADER_LEN: u64 = 32;
const MAX_HEADER: u64 = 64 << 20;
const MAX_TEST_STREAM: u64 = 64 << 20;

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
const METHOD_PPMD: &[u8] = &[0x03, 0x04, 0x01];
const METHOD_BZIP2: &[u8] = &[0x04, 0x02, 0x02];

/// How the bytes behind the AES layer are encoded.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Codec {
    Copy,
    Lzma { props: [u8; 5] },
    Lzma2 { dict: u8 },
    Deflate,
    /// PPMd variant H; `props` = model order, then the memory size (u32 LE).
    Ppmd { props: [u8; 5] },
    Bzip2,
}

impl Codec {
    /// 7z2john / hashcat "data type" of the hash.
    fn hash_type(self) -> u8 {
        match self {
            Codec::Copy => 0,
            Codec::Lzma { .. } => 1,
            Codec::Lzma2 { .. } => 2,
            Codec::Ppmd { .. } => 3,
            Codec::Bzip2 => 6,
            Codec::Deflate => 7,
        }
    }
    fn attributes(self) -> Vec<u8> {
        match self {
            Codec::Lzma { props } | Codec::Ppmd { props } => props.to_vec(),
            Codec::Lzma2 { dict } => vec![dict],
            Codec::Copy | Codec::Deflate | Codec::Bzip2 => vec![],
        }
    }
}

/// An encrypted 7z stream and how to recognise its correct decryption.
pub struct SevenZip {
    pub cycles: u8,
    pub salt: Vec<u8>,
    pub iv: [u8; 16],
    /// The encrypted stream (a multiple of the AES block).
    pub data: Vec<u8>,
    /// Bytes the AES layer decrypts to; the rest of the last block is zero padding.
    pub aes_out: u64,
    pub codec: Codec,
    /// Size of the codec's output.
    pub decoded: u64,
    /// CRC-32 of the first `crc_len` decoded bytes. `None` when filters (such as
    /// BCJ) follow the codec: then only an exact, error-free decode is checked.
    pub crc: Option<u32>,
    pub crc_len: u64,
}

impl SevenZip {
    /// The hashcat (-m 11600) / John the Ripper line.
    pub(crate) fn hash(&self) -> Option<String> {
        let crc = self.crc?;
        let mut s = format!(
            "$7z${}${}${}${}${}${}${crc}${}${}${}",
            self.codec.hash_type(),
            self.cycles,
            self.salt.len(),
            hex(&self.salt),
            16,
            hex(&self.iv),
            self.data.len(),
            self.aes_out,
            hex(&self.data)
        );
        if self.codec != Codec::Copy {
            s += &format!("${}${}", self.crc_len, hex(&self.codec.attributes()));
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
    pack_streams: usize,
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

    /// File offset of the first pack stream of every folder.
    fn folder_offsets(&self) -> Vec<(u64, u64)> {
        let mut at = SIGNATURE_HEADER_LEN + self.pack_pos;
        let mut stream = 0;
        let mut out = vec![];
        for f in &self.folders {
            let size: u64 = self.pack_sizes.get(stream..stream + f.pack_streams).map(|s| s.iter().sum()).unwrap_or(0);
            out.push((at, size));
            at += size;
            stream += f.pack_streams;
        }
        out
    }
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
        if pack_streams > 1 {
            for _ in 0..pack_streams {
                c.number()?;
            }
        }
        Ok(Folder { coders, bind_pairs, pack_streams, ..Folder::default() })
    }

    /// The folder's final output: the one output stream no other coder reads.
    fn output_size(&self) -> u64 {
        let out = (0..self.unpack_sizes.len()).find(|o| !self.bind_pairs.iter().any(|&(_, b)| b == *o));
        out.and_then(|o| self.unpack_sizes.get(o)).copied().unwrap_or(0)
    }

    /// Coder indices in decoding order, from the packed stream to the output.
    /// Only for chains of one-input, one-output coders (for those, a coder's
    /// stream indices equal its coder index).
    fn decode_order(&self) -> Option<Vec<usize>> {
        if self.coders.iter().any(|c| c.inputs != 1 || c.outputs != 1) {
            return None;
        }
        let mut at = (0..self.coders.len()).find(|i| !self.bind_pairs.iter().any(|&(input, _)| input == *i))?;
        let mut order = vec![at];
        while let Some(&(next, _)) = self.bind_pairs.iter().find(|&&(_, output)| output == at) {
            order.push(next);
            at = next;
        }
        (order.len() == self.coders.len()).then_some(order)
    }

    fn is_encrypted(&self) -> bool {
        self.coders.iter().any(|c| c.method == METHOD_AES)
    }

    fn method_names(&self) -> String {
        let order = self.decode_order().unwrap_or_else(|| (0..self.coders.len()).collect());
        order.iter().map(|&i| method_name(&self.coders[i].method)).collect::<Vec<_>>().join(" -> ")
    }
}

fn method_name(m: &[u8]) -> &'static str {
    match m {
        METHOD_AES => "AES-256",
        METHOD_COPY => "Copy",
        METHOD_LZMA => "LZMA",
        METHOD_LZMA2 => "LZMA2",
        METHOD_DEFLATE => "Deflate",
        METHOD_PPMD => "PPMd",
        METHOD_BZIP2 => "BZip2",
        [0x03, 0x03, 0x01, 0x03] => "BCJ",
        [0x03, 0x03, 0x01, 0x1B] => "BCJ2",
        [0x03] => "Delta",
        _ => "unknown",
    }
}

fn codec_of(coder: &Coder) -> Option<Codec> {
    match coder.method.as_slice() {
        METHOD_COPY => Some(Codec::Copy),
        METHOD_LZMA => Some(Codec::Lzma { props: coder.props.get(..5)?.try_into().ok()? }),
        METHOD_LZMA2 => Some(Codec::Lzma2 { dict: *coder.props.first()? }),
        METHOD_DEFLATE => Some(Codec::Deflate),
        METHOD_PPMD => Some(Codec::Ppmd { props: coder.props.get(..5)?.try_into().ok()? }),
        METHOD_BZIP2 => Some(Codec::Bzip2),
        _ => None,
    }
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

/// The coders of an encrypted folder, if it is AES -> codec [-> filters].
struct Chain {
    codec: Codec,
    aes_props: Vec<u8>,
    aes_out: u64,
    decoded: u64,
    filtered: bool,
}

fn chain_of(f: &Folder) -> Option<Chain> {
    let order = f.decode_order()?;
    let aes = order[0];
    if f.coders[aes].method != METHOD_AES {
        return None;
    }
    let aes_out = *f.unpack_sizes.get(aes)?;
    let (codec, decoded) = match order.get(1) {
        Some(&i) => (codec_of(&f.coders[i])?, *f.unpack_sizes.get(i)?),
        None => (Codec::Copy, aes_out),
    };
    Some(Chain { codec, aes_props: f.coders[aes].props.clone(), aes_out, decoded, filtered: order.len() > 2 })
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

pub fn analyze(read_at: &mut dyn FnMut(u64, usize) -> R<Vec<u8>>, start: u64) -> R<Target> {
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
        id::HEADER => from_header(&header[1..], read_at, base),
        id::ENCODED_HEADER => {
            let streams = Streams::read(&mut c)?;
            let folder = streams.folders.first().ok_or("corrupted 7z header")?;
            let (offset, size) = streams.folder_offsets()[0];
            if folder.is_encrypted() {
                let mut t = target_from(folder, &streams.files[0], read_at, base + offset, size)?;
                t.details.insert(0, "Scope       : headers and file names encrypted (-mhe)".into());
                return Ok(t);
            }
            // compressed, not encrypted: unpack it and read the real header
            let chain = folder.coders.first().and_then(codec_of).ok_or("unsupported 7z header compression")?;
            let packed = read_at(base + offset, size as usize)?;
            let mut plain = vec![];
            decode(chain, &mut &packed[..], folder.output_size(), &mut plain).map_err(|e| format!("cannot unpack the 7z header: {e}"))?;
            if plain.first() != Some(&id::HEADER) {
                return Err("corrupted 7z header".into());
            }
            from_header(&plain[1..], read_at, base)
        }
        _ => Err("corrupted 7z header".into()),
    }
}

fn from_header(h: &[u8], read_at: &mut dyn FnMut(u64, usize) -> R<Vec<u8>>, base: u64) -> R<Target> {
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

    // the cheapest encrypted folder that can be checked
    let offsets = streams.folder_offsets();
    let mut first_file = 0;
    let mut best: Option<(usize, usize)> = None;
    for (i, f) in streams.folders.iter().enumerate() {
        if f.is_encrypted() && chain_of(f).is_some() {
            let better = best.is_none_or(|(b, _)| (chain_of(f).unwrap().filtered, offsets[i].1) < (chain_of(&streams.folders[b]).unwrap().filtered, offsets[b].1));
            if better {
                best = Some((i, first_file));
            }
        }
        first_file += streams.files.get(i).map(|v| v.len()).unwrap_or(0);
    }

    let Some((i, file)) = best else {
        if streams.folders.iter().any(|f| f.is_encrypted()) {
            let mut t = Target::new("7z", "7-Zip AES-256");
            let chains: Vec<String> = streams.folders.iter().filter(|f| f.is_encrypted()).map(|f| f.method_names()).collect();
            t.details.push(format!("Coders      : {}", chains.join(", ")));
            t.note = Some("this 7z coder chain is not supported".into());
            return Ok(t);
        }
        return Ok(Target::plain("7z"));
    };
    let folder = &streams.folders[i];
    let (offset, size) = offsets[i];
    let mut t = target_from(folder, &streams.files[i], read_at, base + offset, size)?;
    t.details.insert(0, "Scope       : only file contents encrypted (names in clear)".into());
    if let Some(name) = with_data.get(file) {
        let others = streams.files[i].len().saturating_sub(1);
        let block = if others > 0 { format!(" (+{others} more in this block)") } else { String::new() };
        t.details.insert(1, format!("Test file   : {name}{block}, {} files in the archive", with_data.len()));
    }
    Ok(t)
}

fn target_from(
    folder: &Folder,
    files: &[(u64, Option<u32>)],
    read_at: &mut dyn FnMut(u64, usize) -> R<Vec<u8>>,
    offset: u64,
    size: u64,
) -> R<Target> {
    let mut t = Target::new("7z", "7-Zip AES-256 (CBC), key: SHA-256 × 2^cycles");
    t.details.push(format!("Coders      : {}", folder.method_names()));
    let Some(chain) = chain_of(folder) else {
        t.note = Some("this 7z coder chain is not supported".into());
        return Ok(t);
    };
    let (cycles, salt, iv) = aes_params(&chain.aes_props)?;
    if size > MAX_TEST_STREAM {
        t.note = Some("the smallest encrypted block is larger than 64 MB - unsupported".into());
        return Ok(t);
    }
    // filters after the codec change the bytes the CRC covers: then only an exact decode can be checked
    let (crc, crc_len) = match (chain.filtered, folder.crc, files.first()) {
        (true, _, _) => (None, chain.decoded),
        (false, Some(crc), _) => (Some(crc), chain.decoded),
        (false, None, Some(&(len, Some(crc)))) => (Some(crc), len),
        _ => (None, chain.decoded),
    };
    let sz = SevenZip {
        cycles,
        salt,
        iv,
        data: read_at(offset, size as usize)?,
        aes_out: chain.aes_out,
        codec: chain.codec,
        decoded: chain.decoded,
        crc,
        crc_len,
    };
    t.method = format!("7-Zip AES-256 (CBC), key: SHA-256 × 2^{cycles} = {}", crate::log::num(1u128 << cycles));
    t.details.push(format!("Test block  : {} B encrypted, {} B decoded", sz.data.len(), sz.decoded));
    if !sz.salt.is_empty() {
        t.details.push(format!("Salt        : {}", hex(&sz.salt)));
    }
    t.details.push(format!("IV          : {}", hex(&sz.iv)));
    match sz.crc {
        Some(crc) => t.details.push(format!("CRC32       : {crc:08x} (of the first {} B)", sz.crc_len)),
        None => t.note = Some("a filter (e.g. BCJ for executables) follows the compression, so matches are checked by an exact unpack only and reported as possible passwords; hashcat cannot use this hash".into()),
    }
    t.hash = sz.hash();
    t.hashcat_mode = Some(11600);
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
}
