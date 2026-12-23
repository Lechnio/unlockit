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
}

fn method_of(v: u32, cfm: Option<&[u8]>) -> Method {
    match (v, cfm) {
        (..=3, _) => Method::Rc4,
        (_, Some(b"V2")) => Method::Rc4,
        (_, Some(b"AESV2")) => Method::Aes128,
        (_, Some(b"AESV3")) => Method::Aes256,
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
            decrypt_strings(&mut item.obj, &crypt, strings, *num, item.generation);
        }
        let ty = match &item.obj {
            Obj::Dict(dict) => name_of(get(dict, b"Type")),
            _ => None,
        };
        if let Some(data) = &mut item.stream {
            let plain_metadata = ty.as_deref() == Some(b"Metadata") && !pdf.encrypt_metadata;
            if streams != Method::None && !plain_metadata && ty.as_deref() != Some(b"XRef") {
                *data = crypt.apply(streams, *num, item.generation, data);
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
    /// Algorithm 1: RC4 and AES-128 use a key per object; AES-256 the file key itself.
    fn object_key(&self, method: Method, num: u32, generation: u32) -> Vec<u8> {
        if method == Method::Aes256 {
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

    fn apply(&self, method: Method, num: u32, generation: u32, data: &[u8]) -> Vec<u8> {
        let key = self.object_key(method, num, generation);
        match method {
            Method::None => data.to_vec(),
            Method::Rc4 => {
                let mut out = data.to_vec();
                rc4(&key, &mut out);
                out
            }
            Method::Aes128 | Method::Aes256 => aes_cbc_decrypt(&key, data),
        }
    }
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

fn decrypt_strings(obj: &mut Obj, crypt: &Crypt, method: Method, num: u32, generation: u32) {
    match obj {
        Obj::Str(s) => *s = crypt.apply(method, num, generation, s),
        Obj::Arr(items) => items.iter_mut().for_each(|o| decrypt_strings(o, crypt, method, num, generation)),
        Obj::Dict(dict) => dict.iter_mut().for_each(|(_, o)| decrypt_strings(o, crypt, method, num, generation)),
        _ => {}
    }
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

    /// A one-page R3 document written here: its content stream and /Info string RC4-encrypted.
    fn encrypted_document() -> (Vec<u8>, Vec<u8>) {
        let Kind::Pdf(pdf) = crate::pdf::target(3, false, b"dcba") else { unreachable!() };
        let key = pdf.file_key_from_user(b"dcba").unwrap();
        let crypt = Crypt { key: &key, key_len: 16 };
        let mut content = Vec::new();
        {
            use std::io::Write;
            let mut z = flate2::write::ZlibEncoder::new(&mut content, flate2::Compression::default());
            z.write_all(b"BT /F1 24 Tf 72 700 Td (unlocked) Tj ET").unwrap();
            z.finish().unwrap();
        }
        let content = crypt.apply(Method::Rc4, 4, 0, &content);
        let title = crypt.apply(Method::Rc4, 6, 0, b"Secret title");
        let hexs = |b: &[u8]| crate::archive::hex(b);
        let mut f = b"%PDF-1.4\n".to_vec();
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
            String::new(),
            format!("<< /Filter /Standard /V 2 /R 3 /Length 128 /P -4 /O <{}> /U <{}> >>", hexs(&pdf.o), hexs(&pdf.u)),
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
        let (file, key) = encrypted_document();
        let t = analyze_bytes(&file).unwrap();
        let Some(Kind::Pdf(pdf)) = &t.kind else { panic!("not read as an encrypted PDF") };
        assert!(pdf.check(b"dcba"));
        let (copy, n) = unlocked_bytes(&file, pdf, &key).unwrap();
        assert_eq!(n, 5, "every object but the encryption dictionary");
        let again = analyze_bytes(&copy).unwrap();
        assert!(again.kind.is_none(), "the copy is not encrypted");
        let text = String::from_utf8_lossy(&copy);
        assert!(text.contains(&crate::archive::hex(b"Secret title")), "the /Info string is decrypted");
        let start = copy.windows(7).position(|w| w == b"stream\n").unwrap() + 7;
        let mut plain = String::new();
        flate2::read::ZlibDecoder::new(&copy[start..]).read_to_string(&mut plain).unwrap();
        assert!(plain.contains("(unlocked) Tj"), "the content stream is decrypted");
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
