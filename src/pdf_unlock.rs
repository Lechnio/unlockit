// Author: Lechnio (https://github.com/Lechnio)
//! A decrypted copy of a PDF without its passwords and restrictions (what
//! `qpdf --decrypt` writes): every string and stream decrypted with the file
//! key, objects in object streams unpacked, and a new cross-reference table
//! and trailer without /Encrypt. Content streams are copied as they are
//! (still compressed), so pages look exactly as before.

use super::{Dict, Obj, Parser, Pdf, R, filter_method, find_trailer, get, is_delim, is_ws, md5, name_of, obj_number_before, positions, rc4, resolve};
use aes::cipher::{BlockDecrypt, KeyInit};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Where the copy of `input` goes: `<name>.unlocked.pdf` beside it.
pub fn unlocked_path(input: &Path) -> PathBuf {
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    input.with_file_name(format!("{stem}.unlocked.pdf"))
}

#[derive(Clone, Copy, PartialEq)]
enum Method {
    None,
    Rc4,
    Aes128,
    Aes256,
    /// AESV4 (ISO/TS 32003, R7): AES-256-GCM.
    Aes256Gcm,
}

fn method_of(v: u32, cfm: Option<&[u8]>) -> Method {
    match (v, cfm) {
        (..=3, _) => Method::Rc4,
        (_, Some(b"V2")) => Method::Rc4,
        (_, Some(b"AESV2")) => Method::Aes128,
        (_, Some(b"AESV3")) => Method::Aes256,
        (_, Some(b"AESV4")) => Method::Aes256Gcm,
        // a missing StmF / StrF is the Identity filter
        _ => Method::None,
    }
}

/// One object of the file, its last definition.
struct Item {
    generation: u32,
    obj: Obj,
    stream: Option<Vec<u8>>,
    /// Where it was defined (later definitions win).
    at: usize,
}

/// Writes the decrypted copy of `input`; `key` = the file key. Returns how
/// many objects were written.
pub fn write_unlocked(input: &Path, pdf: &Pdf, key: &[u8], out: &Path) -> R<usize> {
    let d = std::fs::read(input).map_err(|e| format!("cannot read {}: {e}", input.display()))?;
    let data = unlocked_bytes(&d, pdf, key)?;
    std::fs::write(out, &data.0).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    Ok(data.1)
}

fn unlocked_bytes(d: &[u8], pdf: &Pdf, key: &[u8]) -> R<(Vec<u8>, usize)> {
    let trailer = find_trailer(d).ok_or("PDF: the trailer could not be read")?;
    let encrypt_obj = match get(&trailer, b"Encrypt") {
        Some(Obj::Ref(n, g)) => Some((*n, *g)),
        _ => None,
    };
    let enc = match resolve(d, get(&trailer, b"Encrypt")) {
        Some(Obj::Dict(e)) => e,
        _ => return Err("PDF: the encryption dictionary could not be found".into()),
    };
    let streams = method_of(pdf.v, filter_method(d, &enc, b"StmF").as_deref());
    let strings = method_of(pdf.v, filter_method(d, &enc, b"StrF").as_deref());
    let crypt = Crypt { key, key_len: pdf.key_len };

    let mut items = read_objects(d, encrypt_obj);
    // decrypt, then unpack the object streams (their objects are not encrypted again)
    let mut packed = vec![];
    for (num, item) in items.iter_mut() {
        let is_sig = matches!(&item.obj, Obj::Dict(dict) if get(dict, b"ByteRange").is_some());
        if strings != Method::None && !is_sig {
            decrypt_strings(&mut item.obj, &crypt, strings, *num, item.generation)?;
        }
        let ty = match &item.obj {
            Obj::Dict(dict) => name_of(get(dict, b"Type")),
            _ => None,
        };
        if let Some(data) = &mut item.stream {
            let plain_metadata = ty.as_deref() == Some(b"Metadata") && !pdf.encrypt_metadata;
            if streams != Method::None && !plain_metadata && ty.as_deref() != Some(b"XRef") {
                *data = crypt.apply(streams, *num, item.generation, data)?;
            }
        }
        if ty.as_deref() == Some(b"ObjStm") {
            packed.push(*num);
        }
    }
    let mut unpacked: Vec<(u32, Item)> = vec![];
    for num in &packed {
        let item = &items[num];
        let (Obj::Dict(dict), Some(data)) = (&item.obj, &item.stream) else { continue };
        unpacked.extend(unpack_object_stream(d, dict, data, item.at)?);
    }
    items.retain(|_, item| {
        let ty = match &item.obj {
            Obj::Dict(dict) => name_of(get(dict, b"Type")),
            _ => None,
        };
        // the cross-reference streams and object streams are replaced by the new table;
        // the linearization dictionary would describe the old layout
        let linearized = matches!(&item.obj, Obj::Dict(dict) if get(dict, b"Linearized").is_some());
        !matches!(ty.as_deref(), Some(b"XRef" | b"ObjStm")) && !linearized
    });
    for (num, item) in unpacked {
        if items.get(&num).is_none_or(|old| old.at < item.at) {
            items.insert(num, item);
        }
    }
    Ok((serialize(&items, &trailer), items.len()))
}

/// Every "n g obj" of the file, the last definition of each number. Matches
/// inside stream data (binary that happens to read "obj") are skipped.
fn read_objects(d: &[u8], encrypt_obj: Option<(u32, u32)>) -> BTreeMap<u32, Item> {
    let mut items = BTreeMap::new();
    let mut skip_until = 0;
    for p in positions(d, b"obj") {
        if p < skip_until || !d.get(p + 3).is_none_or(|&c| is_ws(c) || is_delim(c)) {
            continue;
        }
        let Some((num, generation)) = obj_number_before(d, p) else { continue };
        let mut ps = Parser { b: d, i: p + 3 };
        let Ok(obj) = ps.value(0) else { continue };
        ps.ws();
        let mut stream = None;
        if let (Obj::Dict(dict), true) = (&obj, d[ps.i..].starts_with(b"stream")) {
            let mut at = ps.i + 6;
            if d.get(at) == Some(&b'\r') {
                at += 1;
            }
            if d.get(at) == Some(&b'\n') {
                at += 1;
            }
            let end = stream_end(d, dict, at);
            stream = Some(d[at..end].to_vec());
            skip_until = end;
        }
        if Some((num, generation)) == encrypt_obj {
            continue;
        }
        items.insert(num, Item { generation, obj, stream, at: p });
    }
    items
}

/// Where a stream's data ends: by /Length when "endstream" follows it, else at "endstream".
fn stream_end(d: &[u8], dict: &Dict, at: usize) -> usize {
    if let Some(Obj::Int(n)) = resolve(d, get(dict, b"Length"))
        && let Some(end) = at.checked_add(n.max(0) as usize).filter(|&e| e <= d.len())
    {
        let mut p = Parser { b: d, i: end };
        p.ws();
        if d[p.i..].starts_with(b"endstream") {
            return end;
        }
    }
    // a wrong /Length: up to "endstream", without the end of line before it
    let found = d[at..].windows(9).position(|w| w == b"endstream").map(|p| p + at).unwrap_or(d.len());
    let mut end = found;
    if end > at && d[end - 1] == b'\n' {
        end -= 1;
    }
    if end > at && d[end - 1] == b'\r' {
        end -= 1;
    }
    end
}

/// The objects of an object stream (decrypted already): a header of
/// "number offset" pairs, then the objects from /First on.
fn unpack_object_stream(d: &[u8], dict: &Dict, data: &[u8], at: usize) -> R<Vec<(u32, Item)>> {
    let filter = match get(dict, b"Filter") {
        Some(Obj::Name(n)) => vec![n.clone()],
        Some(Obj::Arr(a)) => a.iter().filter_map(|f| name_of(Some(f))).collect(),
        _ => vec![],
    };
    let decoded = match filter.as_slice() {
        [] => data.to_vec(),
        [f] if f == b"FlateDecode" => {
            let mut out = vec![];
            flate2::read::ZlibDecoder::new(data).read_to_end(&mut out).map_err(|e| format!("PDF: an object stream does not inflate ({e})"))?;
            out
        }
        _ => return Err("PDF: an object stream uses a filter other than FlateDecode".into()),
    };
    let int = |key: &[u8]| match resolve(d, get(dict, key)) {
        Some(Obj::Int(n)) if n >= 0 => Some(n as usize),
        _ => None,
    };
    let (n, first) = (int(b"N").ok_or("PDF: an object stream without /N")?, int(b"First").ok_or("PDF: an object stream without /First")?);
    let mut header = Parser { b: &decoded, i: 0 };
    let mut out = vec![];
    for _ in 0..n {
        let (Ok(Obj::Int(num)), Ok(Obj::Int(off))) = (header.value(0), header.value(0)) else { break };
        let mut p = Parser { b: &decoded, i: first + off.max(0) as usize };
        if let Ok(obj) = p.value(0) {
            out.push((num as u32, Item { generation: 0, obj, stream: None, at }));
        }
    }
    Ok(out)
}

struct Crypt<'a> {
    key: &'a [u8],
    key_len: usize,
}

impl Crypt<'_> {
    /// Algorithm 1: RC4 and AES-128 use a key per object; AES-256 (CBC and GCM) the file key itself.
    fn object_key(&self, method: Method, num: u32, generation: u32) -> Vec<u8> {
        if matches!(method, Method::Aes256 | Method::Aes256Gcm) {
            return self.key.to_vec();
        }
        let mut m = self.key[..self.key_len].to_vec();
        m.extend_from_slice(&num.to_le_bytes()[..3]);
        m.extend_from_slice(&generation.to_le_bytes()[..2]);
        if method == Method::Aes128 {
            m.extend_from_slice(b"sAlT");
        }
        md5(&m)[..(self.key_len + 5).min(16)].to_vec()
    }

    /// Decrypts a string or stream of object `num`. Only AES-GCM can tell a
    /// wrong key (or damaged data): its tag must match, or this is an error.
    fn apply(&self, method: Method, num: u32, generation: u32, data: &[u8]) -> R<Vec<u8>> {
        let key = self.object_key(method, num, generation);
        Ok(match method {
            Method::None => data.to_vec(),
            Method::Rc4 => {
                let mut out = data.to_vec();
                rc4(&key, &mut out);
                out
            }
            Method::Aes128 | Method::Aes256 => aes_cbc_decrypt(&key, data),
            Method::Aes256Gcm => aes_gcm_decrypt(&key, data).ok_or_else(|| {
                if data.len() < GCM_IV + GCM_TAG {
                    format!("PDF: object {num} {generation}: {} bytes are too few for AES-GCM (IV and tag are 28)", data.len())
                } else {
                    format!("PDF: object {num} {generation}: the AES-GCM tag does not match (a wrong file key or damaged data)")
                }
            })?,
        })
    }
}

const GCM_IV: usize = 12;
const GCM_TAG: usize = 16;

/// AES-256-GCM (NIST SP 800-38D) as ISO/TS 32003 lays it out: the 12-byte
/// IV, the ciphertext, then the 16-byte tag; no additional authenticated
/// data. `None` when the tag does not match.
fn aes_gcm_decrypt(key: &[u8], data: &[u8]) -> Option<Vec<u8>> {
    if key.len() != 32 || data.len() < GCM_IV + GCM_TAG {
        return None;
    }
    let (iv, rest) = data.split_at(GCM_IV);
    let (ct, tag) = rest.split_at(rest.len() - GCM_TAG);
    let (plain, want) = gcm(key, iv.try_into().unwrap(), ct, true);
    (want.iter().zip(tag).fold(0, |acc, (a, b)| acc | (a ^ b)) == 0).then_some(plain)
}

/// GCM without AAD: `data` en- or decrypted in counter mode, and the tag of
/// the ciphertext (`data` itself when `decrypting`, else the output).
fn gcm(key: &[u8], iv: &[u8; GCM_IV], data: &[u8], decrypting: bool) -> (Vec<u8>, [u8; GCM_TAG]) {
    use aes::cipher::BlockEncrypt;
    let aes = aes::Aes256::new(key.into());
    // H = E(0), then the counter blocks IV || 32-bit big-endian n: 1 masks the tag, 2.. the data
    let counter = |n: u32| {
        let mut b = aes::Block::default();
        b[..GCM_IV].copy_from_slice(iv);
        b[GCM_IV..].copy_from_slice(&n.to_be_bytes());
        b
    };
    let n = data.len().div_ceil(16) as u32;
    let mut blocks: Vec<aes::Block> = std::iter::once(aes::Block::default()).chain((1..=n.wrapping_add(1)).map(counter)).collect();
    aes.encrypt_blocks(&mut blocks);
    let out: Vec<u8> = data.chunks(16).zip(&blocks[2..]).flat_map(|(c, k)| c.iter().zip(k.iter()).map(|(a, b)| a ^ b)).collect();
    let ct = if decrypting { data } else { &out };
    let h = u128::from_be_bytes(blocks[0].into());
    let mut y = 0u128;
    for c in ct.chunks(16) {
        let mut b = [0u8; 16];
        b[..c.len()].copy_from_slice(c);
        y = gf128_mul(y ^ u128::from_be_bytes(b), h);
    }
    // the lengths block: the AAD length (0) and the ciphertext length, 64 bits each, in bits
    y = gf128_mul(y ^ (ct.len() as u128 * 8), h);
    (out, (y ^ u128::from_be_bytes(blocks[1].into())).to_be_bytes())
}

/// Multiplication in GF(2^128) as GHASH defines it (SP 800-38D, Algorithm 1):
/// bit 0 is the most significant bit, R = 11100001 || 0^120.
fn gf128_mul(x: u128, y: u128) -> u128 {
    const R: u128 = 0xe1 << 120;
    let (mut z, mut v) = (0u128, y);
    for i in (0..128).rev() {
        if (x >> i) & 1 == 1 {
            z ^= v;
        }
        v = if v & 1 == 1 { (v >> 1) ^ R } else { v >> 1 };
    }
    z
}

/// AES-CBC with the IV in the first 16 bytes and PKCS#7 padding (left in place if it is not valid).
fn aes_cbc_decrypt(key: &[u8], data: &[u8]) -> Vec<u8> {
    if data.len() < 32 || !data.len().is_multiple_of(16) {
        return data.get(16..).map(<[u8]>::to_vec).unwrap_or_default();
    }
    let mut out = Vec::with_capacity(data.len() - 16);
    let mut prev: [u8; 16] = data[..16].try_into().unwrap();
    let mut run = |decrypt: &dyn Fn(&mut aes::Block)| {
        for c in data[16..].as_chunks::<16>().0 {
            let mut block = aes::Block::from(*c);
            decrypt(&mut block);
            out.extend(block.iter().zip(&prev).map(|(b, p)| b ^ p));
            prev = *c;
        }
    };
    if key.len() == 32 {
        let aes = aes::Aes256::new(key.into());
        run(&|b| aes.decrypt_block(b));
    } else {
        let aes = aes::Aes128::new(key.into());
        run(&|b| aes.decrypt_block(b));
    }
    if let Some(&pad) = out.last()
        && (1..=16).contains(&pad)
        && out.len() >= pad as usize
        && out[out.len() - pad as usize..].iter().all(|&b| b == pad)
    {
        out.truncate(out.len() - pad as usize);
    }
    out
}

fn decrypt_strings(obj: &mut Obj, crypt: &Crypt, method: Method, num: u32, generation: u32) -> R<()> {
    match obj {
        Obj::Str(s) => *s = crypt.apply(method, num, generation, s)?,
        Obj::Arr(items) => items.iter_mut().try_for_each(|o| decrypt_strings(o, crypt, method, num, generation))?,
        Obj::Dict(dict) => dict.iter_mut().try_for_each(|(_, o)| decrypt_strings(o, crypt, method, num, generation))?,
        _ => {}
    }
    Ok(())
}

fn serialize(items: &BTreeMap<u32, Item>, trailer: &Dict) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = BTreeMap::new();
    for (num, item) in items {
        offsets.insert(*num, (out.len(), item.generation));
        out.extend_from_slice(format!("{num} {} obj\n", item.generation).as_bytes());
        match (&item.obj, &item.stream) {
            (Obj::Dict(dict), Some(data)) => {
                let mut dict = dict.clone();
                match dict.iter_mut().find(|(k, _)| k == b"Length") {
                    Some((_, v)) => *v = Obj::Int(data.len() as i64),
                    None => dict.push((b"Length".to_vec(), Obj::Int(data.len() as i64))),
                }
                write_obj(&mut out, &Obj::Dict(dict));
                out.extend_from_slice(b"\nstream\n");
                out.extend_from_slice(data);
                out.extend_from_slice(b"\nendstream");
            }
            (obj, _) => write_obj(&mut out, obj),
        }
        out.extend_from_slice(b"\nendobj\n");
    }
    let size = items.keys().next_back().map(|n| n + 1).unwrap_or(1);
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {size}\n").as_bytes());
    for num in 0..size {
        let line = match offsets.get(&num) {
            Some((off, generation)) => format!("{off:010} {generation:05} n \n"),
            None => "0000000000 65535 f \n".into(),
        };
        out.extend_from_slice(line.as_bytes());
    }
    let mut t: Dict = vec![(b"Size".to_vec(), Obj::Int(size as i64))];
    for key in [&b"Root"[..], b"Info", b"ID"] {
        if let Some(v) = get(trailer, key) {
            t.push((key.to_vec(), v.clone()));
        }
    }
    out.extend_from_slice(b"trailer\n");
    write_obj(&mut out, &Obj::Dict(t));
    out.extend_from_slice(format!("\nstartxref\n{xref}\n%%EOF\n").as_bytes());
    out
}

fn write_obj(out: &mut Vec<u8>, obj: &Obj) {
    match obj {
        Obj::Int(n) => out.extend_from_slice(n.to_string().as_bytes()),
        Obj::Real(raw) => out.extend_from_slice(raw),
        Obj::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Obj::Null => out.extend_from_slice(b"null"),
        Obj::Name(n) => write_name(out, n),
        Obj::Str(s) => {
            out.push(b'<');
            out.extend_from_slice(crate::archive::hex(s).as_bytes());
            out.push(b'>');
        }
        Obj::Ref(n, g) => out.extend_from_slice(format!("{n} {g} R").as_bytes()),
        Obj::Arr(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b' ');
                }
                write_obj(out, item);
            }
            out.push(b']');
        }
        Obj::Dict(dict) => {
            out.extend_from_slice(b"<<");
            for (k, v) in dict {
                write_name(out, k);
                out.push(b' ');
                write_obj(out, v);
                out.push(b' ');
            }
            out.extend_from_slice(b">>");
        }
    }
}

fn write_name(out: &mut Vec<u8>, name: &[u8]) {
    out.push(b'/');
    for &b in name {
        if b <= b' ' || b > b'~' || b == b'#' || is_delim(b) {
            out.extend_from_slice(format!("#{b:02X}").as_bytes());
        } else {
            out.push(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::analyze_bytes;
    use crate::archive::Kind;

    /// AES-256-GCM as ISO/TS 32003 lays it out: IV || ciphertext || tag.
    fn gcm_encrypt(key: &[u8], iv: [u8; 12], plain: &[u8]) -> Vec<u8> {
        let (ct, tag) = gcm(key, &iv, plain, false);
        [&iv[..], &ct, &tag].concat()
    }

    /// A one-page document of revision `r` (3 or 7) written here: its content
    /// stream and /Info string encrypted with RC4 (R3) or AES-256-GCM (R7).
    fn encrypted_document(r: u32) -> (Vec<u8>, Vec<u8>) {
        let Kind::Pdf(pdf) = crate::pdf::target(r, false, b"dcba") else { unreachable!() };
        let key = pdf.file_key_from_user(b"dcba").unwrap();
        let crypt = Crypt { key: &key, key_len: pdf.key_len };
        let mut content = Vec::new();
        {
            use std::io::Write;
            let mut z = flate2::write::ZlibEncoder::new(&mut content, flate2::Compression::default());
            z.write_all(b"BT /F1 24 Tf 72 700 Td (unlocked) Tj ET").unwrap();
            z.finish().unwrap();
        }
        let hexs = |b: &[u8]| crate::archive::hex(b);
        let (content, title, enc) = if r == 7 {
            let enc = format!(
                "<< /Filter /Standard /V 6 /R 7 /Length 256 /P -4 /O <{}> /U <{}> /OE <{}> /UE <{}> /Perms <{}> \
                 /CF << /StdCF << /AuthEvent /DocOpen /CFM /AESV4 /Length 32 >> >> /StmF /StdCF /StrF /StdCF >>",
                hexs(&pdf.o),
                hexs(&pdf.u),
                hexs(&pdf.oe),
                hexs(&pdf.ue),
                hexs(&[0; 16])
            );
            (gcm_encrypt(&key, [1; 12], &content), gcm_encrypt(&key, [2; 12], b"Secret title"), enc)
        } else {
            let enc = format!("<< /Filter /Standard /V 2 /R 3 /Length 128 /P -4 /O <{}> /U <{}> >>", hexs(&pdf.o), hexs(&pdf.u));
            (crypt.apply(Method::Rc4, 4, 0, &content).unwrap(), crypt.apply(Method::Rc4, 6, 0, b"Secret title").unwrap(), enc)
        };
        let mut f = b"%PDF-1.4\n".to_vec();
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
            String::new(),
            enc,
            format!("<< /Title <{}> >>", hexs(&title)),
        ];
        for (i, body) in objects.iter().enumerate() {
            f.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            if i == 3 {
                f.extend_from_slice(format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", content.len()).as_bytes());
                f.extend_from_slice(&content);
                f.extend_from_slice(b"\nendstream");
            } else {
                f.extend_from_slice(body.as_bytes());
            }
            f.extend_from_slice(b"\nendobj\n");
        }
        let id = hexs(&pdf.id);
        f.extend_from_slice(format!("trailer\n<< /Size 7 /Root 1 0 R /Info 6 0 R /Encrypt 5 0 R /ID [<{id}><{id}>] >>\n%%EOF\n").as_bytes());
        (f, key)
    }

    #[test]
    fn writes_a_decrypted_copy() {
        for r in [3, 7] {
            let (file, key) = encrypted_document(r);
            let t = analyze_bytes(&file).unwrap();
            let Some(Kind::Pdf(pdf)) = &t.kind else { panic!("R{r}: not read as an encrypted PDF") };
            assert!(pdf.check(b"dcba"), "R{r}");
            assert_eq!(pdf.file_key_from_user(b"dcba").as_deref(), Some(&key[..]), "R{r}");
            if r == 7 {
                assert_eq!((pdf.v, pdf.cfm.as_deref()), (6, Some(&b"AESV4"[..])));
                assert!(t.method.starts_with("AES-256-GCM, Standard security handler R7 (ISO/TS 32003)"), "{}", t.method);
            }
            let (copy, n) = unlocked_bytes(&file, pdf, &key).unwrap();
            assert_eq!(n, 5, "R{r}: every object but the encryption dictionary");
            let again = analyze_bytes(&copy).unwrap();
            assert!(again.kind.is_none(), "R{r}: the copy is not encrypted");
            let text = String::from_utf8_lossy(&copy);
            assert!(text.contains(&crate::archive::hex(b"Secret title")), "R{r}: the /Info string is decrypted");
            let start = copy.windows(7).position(|w| w == b"stream\n").unwrap() + 7;
            let mut plain = String::new();
            flate2::read::ZlibDecoder::new(&copy[start..]).read_to_string(&mut plain).unwrap();
            assert!(plain.contains("(unlocked) Tj"), "R{r}: the content stream is decrypted");
        }
    }

    #[test]
    fn r7_wrong_key_or_damage_is_an_error() {
        let (file, key) = encrypted_document(7);
        let t = analyze_bytes(&file).unwrap();
        let Some(Kind::Pdf(pdf)) = &t.kind else { panic!() };
        let mut wrong = key.clone();
        wrong[0] ^= 1;
        let e = unlocked_bytes(&file, pdf, &wrong).unwrap_err();
        assert!(e.contains("tag does not match"), "{e}");
        // one flipped byte of the content stream
        let at = file.windows(7).position(|w| w == b"stream\n").unwrap() + 7 + 20;
        let mut damaged = file.clone();
        damaged[at] ^= 0x40;
        let e = unlocked_bytes(&damaged, pdf, &key).unwrap_err();
        assert!(e.contains("object 4 0") && e.contains("tag"), "{e}");
    }

    /// NIST GCM test cases 13 and 14 (AES-256, zero key and IV), and a
    /// partial last block made with Python's `cryptography` (AESGCM).
    #[test]
    fn aes_gcm_vectors() {
        let unhex = |s: &str| crate::pdf::unhex_key(s).unwrap();
        let zero = [0u8; 32];
        let tc13 = [&[0u8; 12][..], &unhex("530f8afbc74536b9a963b4f1c4cb738b")].concat();
        assert_eq!(aes_gcm_decrypt(&zero, &tc13).as_deref(), Some(&b""[..]));
        let tc14 = [&[0u8; 12][..], &unhex("cea7403d4d606b6e074ec5d3baf39d18d0d1c8a799996bf0265b98b5d48ab919")].concat();
        assert_eq!(aes_gcm_decrypt(&zero, &tc14).as_deref(), Some(&[0u8; 16][..]));
        let key: Vec<u8> = (0..32).collect();
        let iv: [u8; 12] = std::array::from_fn(|i| 100 + i as u8);
        let plain = b"GCM test, a partial last block: 37 b";
        let python = unhex("0f5893460d8c25ea12423ec8aa0418892ba36a2ae70d800687b3c02798c89f68a7de60a2c52c79605643b1a004b99e03e3bc34e5");
        let data = [&iv[..], &python].concat();
        assert_eq!(aes_gcm_decrypt(&key, &data).as_deref(), Some(&plain[..]));
        assert_eq!(gcm_encrypt(&key, iv, plain), data);
        for i in [0, 12, data.len() - 1] {
            let mut bad = data.clone();
            bad[i] ^= 1;
            assert_eq!(aes_gcm_decrypt(&key, &bad), None, "byte {i} flipped");
        }
        assert_eq!(aes_gcm_decrypt(&key, &data[..27]), None);
    }

    #[test]
    fn aes_padding_is_removed() {
        use aes::cipher::BlockEncrypt;
        let key = [3u8; 16];
        let iv = [5u8; 16];
        let mut block = aes::Block::from(std::array::from_fn::<u8, 16, _>(|i| if i < 5 { b"hello"[i] ^ iv[i] } else { 11 ^ iv[i] }));
        aes::Aes128::new(&key.into()).encrypt_block(&mut block);
        assert_eq!(aes_cbc_decrypt(&key, &[&iv[..], &block[..]].concat()), b"hello");
    }
}
