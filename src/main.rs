// Author: Lechnio (https://github.com/Lechnio)
//! unlockit: analyzing and recovering passwords of RAR/ZIP/7z archives and PDF documents.
//! A single executable with no external runtime dependencies. Started without
//! arguments it opens a window (see `gui`); with a file it works in the console.

mod archive;
#[cfg(test)]
mod bench;
#[cfg(test)]
mod brute_table;
mod candidates;
mod check;
mod cpu;
mod gpu;
#[cfg(feature = "gui")]
mod gui;
mod kdf;
mod known_file;
mod log;
mod pdf;
mod sevenzip;
#[cfg(test)]
mod signature_compile;
mod signatures;
mod state;
mod zipcrypto_attack;

use archive::{Kind, Target, hex};
use candidates::{Dict, Mask, default_rules};
use clap::Parser;
use state::{Control, Outcome, Resume, State};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

const SYMBOLS: &str = " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

const EXIT_FOUND: i32 = 0;
const EXIT_NOT_FOUND: i32 = 1;
const EXIT_ERROR: i32 = 2;
const EXIT_INTERRUPTED: i32 = 130;

/// Recover the password of a RAR, ZIP or 7z archive or a PDF document.
/// Just give the file: without other options an automatic attack runs on the GPU.
#[derive(Parser)]
#[command(name = "unlockit", version, about, long_about = None)]
struct Cli {
    /// Path to the .rar / .zip / .7z / .pdf file, or to a text file with a $pdf$ hash
    archive: PathBuf,

    /// Digits 0-9
    #[arg(short = 'n', long)]
    numbers: bool,
    /// Lowercase letters a-z
    #[arg(short = 'l', long, visible_alias = "small")]
    lower: bool,
    /// Uppercase letters A-Z
    #[arg(short = 'u', long, visible_alias = "big")]
    upper: bool,
    /// The remaining printable ASCII characters (space and symbols)
    #[arg(short = 's', long, visible_alias = "other")]
    symbols: bool,
    /// Shorthand for -n -l -u -s (all ASCII characters)
    #[arg(short = 'a', long)]
    all: bool,
    /// Custom character set (instead of the flags above)
    #[arg(short = 'c', long, value_name = "CHARS")]
    charset: Option<String>,

    /// Minimum password length
    #[arg(long, default_value_t = 1)]
    min: usize,
    /// Maximum password length
    #[arg(long, visible_alias = "size", default_value_t = 8)]
    max: usize,

    /// Dictionary attack with rules (file: one word per line) instead of a mask
    #[arg(short = 'w', long, value_name = "FILE")]
    wordlist: Option<PathBuf>,

    /// PDF with a 40-bit key: try every file key (2^40) instead of passwords.
    /// It opens the document whatever the password; the default when no attack is given
    #[arg(long)]
    key_search: bool,

    /// PDF that opens without a password: also search for its owner
    /// (permissions) password. Without it only the unlocked copy is written
    #[arg(long)]
    owner_password: bool,

    /// Compute on the CPU only (for testing: the GPU is the default and much faster)
    #[arg(long)]
    cpu: bool,
    /// The GPU is the default; kept for older command lines
    #[arg(long, hide = true, conflicts_with = "cpu")]
    gpu: bool,
    /// GPU API: auto = CUDA on NVIDIA when available, otherwise OpenCL
    #[arg(long, value_enum, value_name = "API", default_value = "auto")]
    gpu_api: gpu::Api,
    /// Number of CPU threads (default: all)
    #[arg(long, value_name = "N")]
    threads: Option<usize>,

    /// Resume an interrupted run for this file (flags loaded from the cache)
    #[arg(long)]
    resume: bool,
    /// Ignore the saved state and start over
    #[arg(long, conflicts_with = "resume")]
    restart: bool,

    /// Only detect the encryption and show the hash, do not crack
    #[arg(long)]
    hash: bool,

    /// Assume nothing about the content. By default a file stored in an archive
    /// without compression is taken to start with its type's header (e.g. PNG),
    /// and a PDF's FlateDecode stream with a zlib header, which rejects wrong
    /// passwords early; this turns that off (slower). Use it if a run said it
    /// relied on such an assumption and found nothing
    #[arg(long, visible_alias = "no-shortcuts")]
    false_extensions: bool,

    /// ZipCrypto: the original of any file in the archive (matched by size and
    /// CRC). Decrypts the whole archive without the password, usually in seconds.
    #[arg(long, value_name = "FILE")]
    known_file: Option<PathBuf>,
}

impl Cli {
    fn charset(&self) -> Option<Vec<u8>> {
        if let Some(cs) = &self.charset {
            return Some(charset_of(&[cs.as_bytes()]));
        }
        let mut parts: Vec<&[u8]> = vec![];
        if self.all || self.numbers {
            parts.push(DIGITS);
        }
        if self.all || self.lower {
            parts.push(LOWER);
        }
        if self.all || self.upper {
            parts.push(UPPER);
        }
        if self.all || self.symbols {
            parts.push(SYMBOLS.as_bytes());
        }
        (!parts.is_empty()).then(|| charset_of(&parts))
    }
}

const DIGITS: &[u8] = b"0123456789";
const LOWER: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
const UPPER: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// The characters of all parts, sorted, each once.
fn charset_of(parts: &[&[u8]]) -> Vec<u8> {
    let mut v: Vec<u8> = parts.concat();
    v.sort_unstable();
    v.dedup();
    v
}

enum Attack {
    Mask(Mask),
    Dictionary(PathBuf),
    /// Nothing chosen: the stages of `auto_stages` (or the PDF key search).
    Auto,
}

impl Attack {
    /// Identifies the keyspace, so a saved position is reused only for the same one.
    fn signature(&self) -> String {
        match self {
            Attack::Dictionary(w) => format!("dict|{}", w.display()),
            Attack::Mask(m) => format!("mask|{}|{}|{}", hex(&m.charset), m.min, m.max),
            Attack::Auto => "auto".into(),
        }
    }
}

/// What the automatic attack tries, cheapest first. Later stages repeat a
/// small share of the earlier ones; that is far simpler than excluding them.
fn auto_stages() -> Vec<(&'static str, Mask)> {
    let mask = |parts: &[&[u8]], min, max| Mask { charset: charset_of(parts), min, max };
    let all: &[&[u8]] = &[DIGITS, LOWER, UPPER, SYMBOLS.as_bytes()];
    vec![
        ("digits, 1-8 characters", mask(&[DIGITS], 1, 8)),
        ("lowercase letters, 1-6 characters", mask(&[LOWER], 1, 6)),
        ("lowercase letters and digits, 1-7 characters", mask(&[LOWER, DIGITS], 1, 7)),
        ("letters and digits, 1-7 characters", mask(&[LOWER, UPPER, DIGITS], 1, 7)),
        ("all printable ASCII characters, 1-8 characters", mask(all, 1, 8)),
    ]
}

/// One search of a run: the automatic attack has several.
struct Stage {
    name: String,
    /// Another kind than the file's (the PDF file key instead of its password).
    kind: Option<Kind>,
    attack: Attack,
    signature: String,
}

/// The stages of this run, with the signatures their saved state is matched by.
fn stages(cli: &Cli, kind: &Kind, attack: Attack, suffix: &str) -> Result<Vec<Stage>, String> {
    let key_stage = || match kind {
        Kind::Pdf(p) if p.key40_applies() => {
            let attack = Attack::Mask(pdf::Pdf::key40_mask());
            Some(Stage {
                name: "every 40-bit file key (2^40 = 1.1 * 10^12): opens the document whatever the password".into(),
                kind: Some(Kind::PdfKey(p.clone())),
                signature: format!("key40|{}{suffix}", attack.signature()),
                attack,
            })
        }
        _ => None,
    };
    if cli.key_search {
        return key_stage().map(|s| vec![s]).ok_or_else(|| "--key-search needs a PDF with a 40-bit key (R2-R4 with /Length 40)".into());
    }
    Ok(match attack {
        Attack::Auto => match key_stage() {
            Some(s) => vec![s],
            None => auto_stages()
                .into_iter()
                .enumerate()
                .map(|(i, (name, mask))| {
                    let attack = Attack::Mask(mask);
                    Stage { name: name.into(), kind: None, signature: format!("auto{i}|{}{suffix}", attack.signature()), attack }
                })
                .collect(),
        },
        attack => vec![Stage { name: String::new(), kind: None, signature: format!("{}{suffix}", attack.signature()), attack }],
    })
}

struct Plan {
    attack: Attack,
    gpu: bool,
    threads: usize,
}

impl Plan {
    /// From the command line, or from the saved state with `--resume`.
    fn resolve(cli: &Cli, cached: Option<&State>) -> Result<Plan, String> {
        let all_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let (charset, min, max, wordlist, auto, threads) = if cli.resume {
            let st = cached.ok_or("No saved state for this file (or the file has changed). Run without --resume.")?;
            let saved_threads = if st.threads > 0 { st.threads } else { all_threads };
            let auto = st.attack_signature.starts_with("auto") || st.attack_signature.starts_with("key40");
            (st.charset.clone(), st.min, st.max, st.wordlist.as_ref().map(PathBuf::from), auto, saved_threads)
        } else {
            (cli.charset(), cli.min, cli.max, cli.wordlist.clone(), false, all_threads)
        };
        let threads = cli.threads.unwrap_or(threads).max(1);
        let attack = match (wordlist, charset) {
            _ if auto => Attack::Auto,
            (Some(w), _) => Attack::Dictionary(w),
            (None, Some(charset)) => {
                if min < 1 || min > max {
                    return Err("Required: 1 <= --min <= --max".into());
                }
                if max > Mask::MAX_LEN {
                    return Err(format!("--max can be at most {}", Mask::MAX_LEN));
                }
                let mask = Mask { charset, min, max };
                if mask.checked_total().is_none() {
                    return Err("The mask has more than 2^128 (about 3.4 * 10^38) combinations, the most unlockit can number".into());
                }
                Attack::Mask(mask)
            }
            (None, None) => Attack::Auto,
        };
        Ok(Plan { attack, gpu: !cli.cpu, threads })
    }
}

fn main() {
    #[cfg(feature = "gui")]
    if let Some(file) = gui::wanted() {
        std::process::exit(gui::run(file));
    }
    let cli = Cli::parse();
    let ctl = stop_on_ctrl_c();
    std::process::exit(run(&cli, &ctl, &mut Report::default()));
}

/// What a run produced, for the window.
#[derive(Default)]
struct Report {
    /// The password (or a PDF file key in hex).
    found: Option<String>,
    /// The decrypted copy of a PDF, without passwords and restrictions.
    unlocked: Option<PathBuf>,
}

/// The whole job for one file. The window runs this too, in a thread of its own.
fn run(cli: &Cli, ctl: &Control, report: &mut Report) -> i32 {
    if !cli.archive.is_file() {
        error!("File does not exist: {}", cli.archive.display());
        return EXIT_ERROR;
    }
    let size = fs::metadata(&cli.archive).map(|m| m.len()).unwrap_or(0);
    info!("File        : {} ({} B)", cli.archive.display(), log::num(size as u128));

    let target = match archive::analyze(&cli.archive, archive::Options { trust_extensions: !cli.false_extensions }) {
        Ok(t) => t,
        Err(e) => {
            error!("{e}");
            return EXIT_ERROR;
        }
    };
    for line in target_lines(&target) {
        info!("{line}");
    }
    save_hash(&cli.archive, &target);
    if let Some(n) = &target.note {
        warn!("{n}");
    }
    if cli.hash {
        return if target.hash.is_some() { EXIT_FOUND } else { EXIT_NOT_FOUND };
    }
    if let Some(original) = &cli.known_file {
        if !matches!(target.kind, Some(Kind::ZipCrypto { .. })) {
            error!("--known-file works for ZipCrypto archives only");
            return EXIT_ERROR;
        }
        return match known_file::recover_keys(&cli.archive, original) {
            Ok(keys) => write_decrypted(&cli.archive, keys),
            Err(e) => {
                error!("{e}");
                EXIT_ERROR
            }
        };
    }
    if let Some(plan) = &target.zipcrypto_attack
        && confirm_attack(plan)
        && let Some(code) = run_zipcrypto_attack(&cli.archive, plan)
    {
        return code;
    }
    let Some(kind) = &target.kind else {
        error!("This file cannot be cracked by this program (see the note above).");
        return EXIT_ERROR;
    };
    // A PDF that opens without a password: the restrictions go at once, with
    // no search; the owner password itself only when asked for.
    if let Kind::Pdf(p) = kind
        && p.role == pdf::Role::Owner
    {
        unlock_pdf(cli, p, p.file_key_from_user(b""), report);
        let asked = cli.owner_password || cli.charset().is_some() || cli.wordlist.is_some() || cli.resume;
        if !asked && !ask_no("Also look for the owner password itself (not needed to edit or print the copy)?") {
            info!("To look for it later: unlockit \"{}\" --owner-password", cli.archive.display());
            return EXIT_FOUND;
        }
    }

    let state_path = state::path_for(&cli.archive);
    let head = state::head_of(&cli.archive);
    let cached = State::load(&state_path).filter(|st| st.size == size && st.head == head);
    let Plan { attack, gpu, threads } = match Plan::resolve(cli, cached.as_ref()) {
        Ok(plan) => plan,
        Err(e) => {
            error!("{e}");
            return EXIT_ERROR;
        }
    };
    // a run that assumed a file's header covers its range only under that assumption
    let suffix = if target.known_assumption.is_some() { "|known-header" } else { "" };
    let stages = match stages(cli, kind, attack, suffix) {
        Ok(s) => s,
        Err(e) => {
            error!("{e}");
            return EXIT_ERROR;
        }
    };
    // an automatic run goes on with the stage its saved state belongs to
    let saved_stage = cached.as_ref().filter(|_| !cli.restart).and_then(|st| stages.iter().position(|s| s.signature == st.attack_signature));
    let first = saved_stage.unwrap_or(0);
    let many = stages.len() > 1;
    if many {
        info!("Automatic attack in {} stages (to choose yourself: e.g. -l -n --max 6, or -w words.txt):", stages.len());
        for (i, s) in stages.iter().enumerate() {
            info!("  {}. {}", i + 1, s.name);
        }
    } else if !stages[0].name.is_empty() {
        info!("Attack      : {}", stages[0].name);
    }

    for (i, stage) in stages.iter().enumerate().skip(first) {
        let resume = if i == first { resume_point(cli, cached.as_ref(), &stage.signature) } else { None };
        if many {
            info!("Stage {}/{}: {}", i + 1, stages.len(), stage.name);
        }
        let kind = stage.kind.as_ref().unwrap_or(kind);
        let (outcome, total) = match launch(kind, &stage.attack, gpu, threads, cli.gpu_api, ctl, resume) {
            Ok(r) => r,
            Err(e) => {
                error!("{e}");
                return EXIT_ERROR;
            }
        };
        let (possible, possible_count) = ctl.possible.take();
        if possible_count > 0 {
            report_possible(&cli.archive, &possible, possible_count);
        }
        match outcome {
            Outcome::Found(pw) => {
                let _ = fs::remove_file(&state_path);
                announce(cli, kind, &pw, target.hash.as_deref());
                match kind {
                    Kind::Pdf(p) if p.role == pdf::Role::User => unlock_pdf(cli, p, p.file_key_from_user(pw.as_bytes()), report),
                    Kind::PdfKey(p) => unlock_pdf(cli, p, pdf::unhex_key(&pw), report),
                    _ => {}
                }
                report.found = Some(pw);
                return EXIT_FOUND;
            }
            Outcome::Exhausted if possible_count > 0 => {
                let _ = fs::remove_file(&state_path);
                info!("Range exhausted. The password is among the possible passwords - try them on the archive.");
                return EXIT_FOUND;
            }
            Outcome::Exhausted => {
                let _ = fs::remove_file(&state_path);
                if many && i + 1 < stages.len() {
                    info!("Not in stage {} - going on with the next one.", i + 1);
                }
            }
            Outcome::Stopped(position) => {
                let (charset, min, max, wordlist) = match &stage.attack {
                    Attack::Mask(m) => (Some(m.charset.clone()), m.min, m.max, None),
                    Attack::Dictionary(w) => (None, cli.min, cli.max, Some(w.display().to_string())),
                    Attack::Auto => unreachable!("stages are masks or dictionaries"),
                };
                let state = State {
                    archive: cli.archive.display().to_string(),
                    size,
                    head,
                    attack_signature: stage.signature.clone(),
                    charset,
                    min,
                    max,
                    wordlist,
                    gpu,
                    threads,
                    position,
                    total,
                };
                match state.save(&state_path) {
                    Ok(()) => {
                        info!("State saved: {}", state_path.display());
                        info!("The next run on this file goes on from here (--restart = start over).");
                    }
                    Err(e) => error!("Failed to save state: {e}"),
                }
                return EXIT_INTERRUPTED;
            }
        }
    }
    info!("Password not found within the given range.");
    if let Some(assumption) = &target.known_assumption {
        warn!("This run assumed that {assumption}. If that may not hold, the password");
        warn!("could have been missed: run again with --no-shortcuts to search without that assumption.");
    }
    EXIT_NOT_FOUND
}

/// What was found, and how to use it.
fn announce(cli: &Cli, kind: &Kind, found: &str, hash: Option<&str>) {
    let file = cli.archive.display();
    info!("========================================");
    match kind {
        Kind::PdfKey(p) => {
            info!("FILE KEY FOUND: {found}");
            info!("========================================");
            info!("The password itself stays unknown; the key opens the document (also with");
            info!("  qpdf --password-is-hex-key --password={found} --decrypt \"{file}\" out.pdf)");
            if let (Some(hash), 2) = (hash, p.r) {
                info!("  hashcat -m 10420 (finds a password for this key): {hash}:{found}");
            }
        }
        Kind::Pdf(p) if p.role == pdf::Role::Owner => {
            info!("OWNER PASSWORD FOUND: {found:?}");
            info!("========================================");
        }
        _ => {
            info!("PASSWORD FOUND: {found:?}");
            info!("========================================");
        }
    }
}

/// Writes the decrypted copy of a PDF (`<name>.unlocked.pdf`): no password,
/// no restrictions. Not for a `$pdf$` hash, which has no document to copy.
fn unlock_pdf(cli: &Cli, pdf: &pdf::Pdf, key: Option<Vec<u8>>, report: &mut Report) {
    let is_document = fs::File::open(&cli.archive)
        .and_then(|mut f| {
            use std::io::Read;
            let mut head = [0u8; 1024];
            let n = f.read(&mut head)?;
            Ok(head[..n].windows(5).any(|w| w == pdf::SIGNATURE))
        })
        .unwrap_or(false);
    if !is_document {
        info!("This was a hash: the document itself is needed for an unlocked copy.");
        return;
    }
    let Some(key) = key else {
        warn!("The file key could not be derived, so no unlocked copy was written.");
        return;
    };
    let out = pdf::unlocked_path(&cli.archive);
    match pdf::write_unlocked(&cli.archive, pdf, &key, &out) {
        Ok(n) => {
            info!("UNLOCKED COPY: {} - no password, no restrictions ({n} objects)", out.display());
            report.unlocked = Some(out);
        }
        Err(e) => warn!("The unlocked copy could not be written ({e}); qpdf --decrypt can make one."),
    }
}

/// The first Ctrl+C prints a message and asks the workers to stop; the
/// process then exits by itself after saving the state.
fn stop_on_ctrl_c() -> Control {
    let ctl = Control::default();
    let flag = ctl.stop.clone();
    let _ = ctrlc::set_handler(move || {
        if !flag.swap(true, Ordering::SeqCst) {
            warn!("Interrupted (Ctrl+C) - finishing the current batch and saving state for resume...");
        }
    });
    ctl
}

/// Lists the possible passwords (a few) or says where they are (many); they
/// are appended to `<archive>.possible.txt`, so resumed runs add to it.
fn report_possible(archive: &Path, possible: &[String], count: u64) {
    use std::io::Write;
    let mut name = archive.as_os_str().to_os_string();
    name.push(".possible.txt");
    let path = PathBuf::from(name);
    let written = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| possible.iter().try_for_each(|pw| writeln!(f, "{pw}")));
    if count <= 10 {
        info!("Possible passwords (not fully confirmable): {possible:?}");
    } else {
        info!("{} possible passwords (not fully confirmable) - the archive allows only a weak check", log::num(count as u128));
    }
    match written {
        Ok(()) if count as usize > possible.len() => info!("The first {} were written to {}", log::num(possible.len() as u128), path.display()),
        Ok(()) => info!("Written to {}", path.display()),
        Err(e) => error!("Failed to write {}: {e}", path.display()),
    }
}

/// A yes/no question; Enter means yes, and so does having no one to ask
/// (no console, or the window).
fn ask_yes(question: &str) -> bool {
    use std::io::{IsTerminal, Write};
    if !log::interactive() || !std::io::stdin().is_terminal() {
        info!("{question} - yes");
        return true;
    }
    print!("{question} [Y/n] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    !matches!(answer.trim().to_ascii_lowercase().as_str(), "n" | "no")
}

/// A yes/no question whose answer is no unless someone says yes (and no one
/// is asked in the window or without a console).
fn ask_no(question: &str) -> bool {
    use std::io::{IsTerminal, Write};
    if !log::interactive() || !std::io::stdin().is_terminal() {
        return false;
    }
    print!("{question} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes" | "t" | "tak")
}

/// Asks whether to run the ZipCrypto attack.
fn confirm_attack(plan: &archive::AttackPlan) -> bool {
    info!("ZipCrypto is broken: {} ({}) holds enough known bytes to decrypt", plan.file, plan.signature.name);
    info!("the whole archive WITHOUT the password (known-plaintext attack, usually a few minutes).");
    ask_yes("Run the attack instead of guessing the password?")
}

/// Recovers the keys and writes a decrypted copy of the archive; `None` if the
/// attack found nothing and password cracking should go on.
fn run_zipcrypto_attack(archive: &Path, plan: &archive::AttackPlan) -> Option<i32> {
    info!("Known-plaintext attack on {} ...", plan.file);
    let started = std::time::Instant::now();
    let last = std::sync::Mutex::new(started);
    let progress = |done: usize, total: usize| {
        let mut last = last.lock().unwrap();
        if last.elapsed().as_secs() >= 5 && total > 0 {
            *last = std::time::Instant::now();
            info!("Attack: {:.1}% of {} candidates", 100.0 * done as f64 / total as f64, log::num(total as u128));
        }
    };
    let Some(keys) = zipcrypto_attack::attack(&plan.known(), &progress) else {
        warn!("The attack found no keys ({} may not be a real {}) - going on with password cracking", plan.file, plan.signature.name);
        return None;
    };
    info!("Keys found in {}", log::dur(started.elapsed().as_secs_f64()));
    Some(write_decrypted(archive, keys))
}

/// Writes `<archive>.decrypted.zip` with the keys the attack recovered.
fn write_decrypted(archive: &Path, keys: zipcrypto_attack::Keys) -> i32 {
    info!("Keys: {:08x} {:08x} {:08x}", keys.x, keys.y, keys.z);
    let stem = archive.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let out = archive.with_file_name(format!("{stem}.decrypted.zip"));
    match archive::write_decrypted_zip(archive, keys, &out) {
        Ok(n) => {
            info!("========================================");
            info!("ARCHIVE DECRYPTED: {n} files written to {}", out.display());
            info!("========================================");
            info!("The password itself stays unknown; the keys above open this archive (also with bkcrack -k).");
            EXIT_FOUND
        }
        Err(e) => {
            error!("{e}");
            EXIT_ERROR
        }
    }
}

fn save_hash(archive: &Path, target: &Target) {
    let Some(hash) = &target.hash else { return };
    let ext = archive.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("hash") {
        return; // the input already is the hash
    }
    let path = archive.with_extension(format!("{ext}.hash"));
    if fs::write(&path, format!("{hash}\n")).is_ok() {
        info!("Hash saved to: {}", path.display());
    }
}

fn resume_point(cli: &Cli, cached: Option<&State>, signature: &str) -> Option<Resume> {
    let st = cached.filter(|_| !cli.restart)?;
    if st.attack_signature != signature {
        if cli.resume {
            // same keyspace from the state; only the file-header assumption (--false-extensions) differs
            warn!("The saved state was made with a different --no-shortcuts setting - starting over.");
        } else {
            info!("The saved state is for different settings - starting over.");
        }
        return None;
    }
    if !cli.resume {
        info!("Found a saved state for these settings - resuming (--restart = start over).");
    }
    info!("Resuming from: length {}, position {}", st.position.len, log::num(st.position.idx));
    Some(st.position)
}

/// Runs one search; returns the outcome and the size of the keyspace. The
/// GPU is used whenever the format allows it; without a working GPU the CPU takes over.
fn launch(kind: &Kind, attack: &Attack, gpu: bool, threads: usize, api: gpu::Api, ctl: &Control, resume: Option<Resume>) -> Result<(Outcome, u128), String> {
    match attack {
        Attack::Dictionary(path) => {
            let dict = Dict { words: candidates::load_words(path)?, rules: default_rules() };
            info!(
                "Attack      : dictionary {} ({} words x {} rules = {} attempts)",
                path.display(),
                log::num(dict.words.len() as u128),
                dict.rules.len(),
                log::num(dict.total())
            );
            info!("CPU mode    : {threads} threads (dictionary attacks run on the CPU)");
            Ok((cpu::run_dict(kind, &dict, threads, ctl, resume), dict.total()))
        }
        Attack::Mask(mask) => {
            info!(
                "Attack      : mask, set of {} characters, length {}-{}, {} combinations",
                mask.charset.len(),
                mask.min,
                mask.max,
                log::num(mask.total())
            );
            if gpu {
                match gpu::unsupported_reason(kind, mask) {
                    None => match gpu::run_mask(kind, mask, api, ctl, resume) {
                        Ok(outcome) => return Ok((outcome, mask.total())),
                        Err(e) => warn!("GPU unavailable ({e}) - using the CPU"),
                    },
                    Some(reason) => info!("This search runs on the CPU: {reason}"),
                }
            }
            info!("CPU mode    : {threads} threads");
            if matches!(kind, Kind::Rar3Hp { .. } | Kind::Rar3File { .. }) {
                info!("Note: RAR 3.x/4.x has a slow KDF (SHA-1 x 262 144). With longer passwords this will take a while.");
            }
            Ok((cpu::run_mask(kind, mask, threads, ctl, resume), mask.total()))
        }
        Attack::Auto => unreachable!("an automatic attack is split into stages"),
    }
}

/// The analysis as lines of text (the console and the window show the same).
fn target_lines(t: &Target) -> Vec<String> {
    let mut lines = vec![format!("Format      : {}", t.format), format!("Encryption  : {}", t.method)];
    lines.extend(t.details.iter().map(|d| format!("  {d}")));
    if let Some(h) = &t.hash {
        let mode = t.hashcat_mode.map(|m| format!("hashcat -m {m}")).unwrap_or_else(|| "no hashcat mode".into());
        let shown = if h.len() <= 300 { h.clone() } else { format!("{}...{} ({} characters)", &h[..160], &h[h.len() - 40..], h.len()) };
        lines.push(format!("Hash ({mode}, John the Ripper):"));
        lines.push(format!("  {shown}"));
    }
    lines
}
