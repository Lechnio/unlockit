// Author: Lechnio (https://github.com/Lechnio)
//! The window: drop a file, optionally pick the characters or a dictionary,
//! press Start. It runs exactly what the command line runs (`crate::run`), in
//! a thread of its own, and shows its log and progress. Built on egui/eframe,
//! which draws everything itself: the same code on Windows and on Linux
//! (X11 and Wayland), with no GTK or Qt.

use crate::state::Control;
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::thread::JoinHandle;
use std::time::Duration;

/// `Some(file to open)` when the window should open instead of the console:
/// no arguments at all, or (on Windows) a file dropped onto unlockit.exe in
/// Explorer, which starts it with its own console window.
pub fn wanted() -> Option<Option<PathBuf>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => Some(None),
        [one] if own_console() && Path::new(one).is_file() => Some(Some(PathBuf::from(one))),
        _ => None,
    }
}

/// Started from Explorer rather than a terminal: the console is ours alone.
#[cfg(windows)]
fn own_console() -> bool {
    let mut ids = [0u32; 4];
    unsafe { windows_sys::Win32::System::Console::GetConsoleProcessList(ids.as_mut_ptr(), ids.len() as u32) <= 1 }
}

#[cfg(not(windows))]
fn own_console() -> bool {
    false
}

pub fn run(file: Option<PathBuf>) -> i32 {
    #[cfg(windows)]
    if own_console() {
        // the console window Windows opened for us would only stand behind the window
        unsafe { windows_sys::Win32::System::Console::FreeConsole() };
    }
    crate::log::set_interactive(false);
    // the same picture as the .exe's icon (assets/unlockit.rc), for the title bar and the taskbar
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default();
    // No settings are saved (eframe's "persistence" is off); light or dark follows the system at every start.
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("unlockit - password recovery toolkit")
            .with_icon(icon)
            .with_inner_size([1000.0, 940.0])
            .with_min_inner_size([700.0, 600.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    let result = eframe::run_native(
        "unlockit",
        options,
        Box::new(move |cc| {
            // everything 50% larger than egui's dense defaults (Ctrl + / Ctrl - adjust it further)
            cc.egui_ctx.set_zoom_factor(1.5);
            let mut app = App::default();
            if let Some(f) = file {
                app.open(f);
            }
            Ok(Box::new(app))
        }),
    );
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("The window could not open ({e}). Use the command line instead: unlockit --help");
            2
        }
    }
}

#[derive(PartialEq, Clone, Copy)]
enum Mode {
    Auto,
    Mask,
    Dictionary,
}

struct Job {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<(i32, crate::Report)>,
}

/// How the last search ended.
enum Ended {
    Found(String),
    /// A PDF that opened without a password: its unlocked copy is written, no search ran.
    Unlocked,
    NotFound,
    Stopped,
    Failed,
}

/// Opens the folder of `path` with the file selected.
fn show_in_folder(path: &Path) {
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(format!("/select,{}", path.display())).spawn();
    #[cfg(not(windows))]
    let _ = std::process::Command::new("xdg-open").arg(path.parent().unwrap_or(path)).spawn();
}

struct App {
    file: Option<PathBuf>,
    analysis: Vec<String>,
    hash: Option<String>,
    can_crack: bool,
    mode: Mode,
    digits: bool,
    lower: bool,
    upper: bool,
    symbols: bool,
    custom: String,
    min: usize,
    max: usize,
    wordlist: Option<PathBuf>,
    cpu: bool,
    restart: bool,
    job: Option<Job>,
    log: Vec<String>,
    rx: Option<Receiver<String>>,
    ended: Option<Ended>,
    unlocked: Option<PathBuf>,
    closing: bool,
    about: bool,
    logo: Option<egui::TextureHandle>,
}

impl Default for App {
    fn default() -> Self {
        App {
            file: None,
            analysis: vec![],
            hash: None,
            can_crack: false,
            mode: Mode::Auto,
            digits: true,
            lower: true,
            upper: false,
            symbols: false,
            custom: String::new(),
            min: 1,
            max: 6,
            wordlist: None,
            cpu: false,
            restart: false,
            job: None,
            log: vec![],
            rx: None,
            ended: None,
            unlocked: None,
            closing: false,
            about: false,
            logo: None,
        }
    }
}

/// What this version opens, by file type, for Help > About.
const SUPPORTED: &[(&str, &str)] = &[
    (".zip", "ZipCrypto (traditional PKWARE): password search, and decryption without the password from one known file\nWinZip AES-128, AES-192, AES-256"),
    (".rar", "RAR5 (WinRAR 5+): AES-256, PBKDF2-SHA256\nRAR 3.x/4.x: AES-128, with encrypted file names (-hp) or stored files"),
    (".7z", "AES-256, SHA-256 x 2^19, also with encrypted file names\nLZMA, LZMA2, PPMd, BZip2, Deflate or stored"),
    (
        ".pdf",
        "R2: RC4 40-bit, also by trying every file key\nR3/R4: RC4 40-128-bit, AES-128\nR5: AES-256 (Acrobat 9)\nR6: AES-256 (PDF 2.0)\nOwner (permissions) passwords of documents that open without one",
    ),
    (".exe", "Self-extracting RAR, ZIP and 7z archives (SFX)"),
    (".hash", "$pdf$ hashes (pdf2john, hashcat)"),
];

const FILE_TYPES: &[&str] = &["zip", "rar", "7z", "pdf", "exe", "hash"];
const LOG_LINES: usize = 3000;

impl App {
    fn running(&self) -> bool {
        self.job.is_some()
    }

    /// Takes a file and shows its analysis.
    fn open(&mut self, path: PathBuf) {
        self.ended = None;
        self.unlocked = None;
        self.hash = None;
        self.can_crack = false;
        self.analysis = match crate::archive::analyze(&path, crate::archive::Options { trust_extensions: true }) {
            Ok(t) => {
                self.hash = t.hash.clone();
                self.can_crack = t.kind.is_some() || t.zipcrypto_attack.is_some();
                let mut lines = crate::target_lines(&t);
                lines.extend(t.note.iter().map(|n| format!("Note: {n}")));
                lines
            }
            Err(e) => vec![format!("Error: {e}")],
        };
        self.file = Some(path);
    }

    fn charset_flags(&self) -> Vec<String> {
        if !self.custom.is_empty() {
            return vec!["-c".into(), self.custom.clone()];
        }
        [(self.digits, "-n"), (self.lower, "-l"), (self.upper, "-u"), (self.symbols, "-s")].iter().filter(|(on, _)| *on).map(|(_, f)| f.to_string()).collect()
    }

    /// `owner_password`: also search for the owner password of a PDF that opens without one.
    fn start(&mut self, owner_password: bool) {
        let Some(file) = self.file.clone() else { return };
        let mut args: Vec<String> = vec!["unlockit".into(), file.display().to_string()];
        match self.mode {
            Mode::Auto => {}
            Mode::Mask => {
                args.extend(self.charset_flags());
                args.extend(["--min".into(), self.min.to_string(), "--max".into(), self.max.to_string()]);
            }
            Mode::Dictionary => {
                if let Some(w) = &self.wordlist {
                    args.extend(["-w".into(), w.display().to_string()]);
                }
            }
        }
        if self.cpu {
            args.push("--cpu".into());
        }
        if self.restart {
            args.push("--restart".into());
        }
        if owner_password {
            args.push("--owner-password".into());
        }
        let cli = match <crate::Cli as clap::Parser>::try_parse_from(&args) {
            Ok(cli) => cli,
            Err(e) => {
                self.log.push(e.to_string());
                return;
            }
        };
        let (tx, rx) = channel();
        crate::log::set_sink(Some(tx));
        crate::log::clear_latest();
        self.rx = Some(rx);
        self.log.clear();
        self.ended = None;
        self.unlocked = None;
        let stop = Arc::new(AtomicBool::new(false));
        let ctl = Control { stop: stop.clone(), possible: Default::default() };
        let handle = std::thread::spawn(move || {
            let mut report = crate::Report::default();
            let code = crate::run(&cli, &ctl, &mut report);
            (code, report)
        });
        self.job = Some(Job { stop, handle });
    }

    fn stop(&self) {
        if let Some(job) = &self.job
            && !job.stop.swap(true, Ordering::SeqCst)
        {
            crate::warn!("Stopping - finishing the current batch and saving the position...");
        }
    }

    /// New log lines, and the end of the search once its thread is done.
    fn poll(&mut self) {
        if let Some(rx) = &self.rx {
            self.log.extend(rx.try_iter());
            if self.log.len() > LOG_LINES {
                self.log.drain(..self.log.len() - LOG_LINES);
            }
        }
        if self.job.as_ref().is_some_and(|j| j.handle.is_finished()) {
            let job = self.job.take().unwrap();
            let (code, report) = job.handle.join().unwrap_or((crate::EXIT_ERROR, crate::Report::default()));
            let unlocked = report.unlocked.is_some();
            self.unlocked = report.unlocked;
            self.ended = Some(match (code, report.found) {
                (_, Some(found)) => Ended::Found(found),
                (crate::EXIT_FOUND, None) if unlocked => Ended::Unlocked,
                (crate::EXIT_FOUND, None) => Ended::Found(String::new()),
                (crate::EXIT_NOT_FOUND, _) => Ended::NotFound,
                (crate::EXIT_INTERRUPTED, _) => Ended::Stopped,
                _ => Ended::Failed,
            });
            self.restart = false;
        }
    }

    fn drop_zone(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let stroke = if hovering { ui.visuals().selection.stroke } else { ui.visuals().widgets.noninteractive.bg_stroke };
        egui::Frame::group(ui.style()).stroke(egui::Stroke::new(if hovering { 2.5 } else { 1.0 }, stroke.color)).inner_margin(18.0).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.set_min_height(if self.file.is_none() { 120.0 } else { 70.0 });
            ui.vertical_centered(|ui| match &self.file {
                None => {
                    ui.add_space(12.0);
                    ui.label(egui::RichText::new("Drop an archive or a PDF here").size(20.0));
                    ui.label("RAR, ZIP, 7z, PDF - or a $pdf$ hash");
                    ui.add_space(6.0);
                    if ui.add_enabled(!self.running(), egui::Button::new("Choose a file...")).clicked() {
                        self.pick_file();
                    }
                }
                Some(f) => {
                    let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    ui.label(egui::RichText::new(name).size(18.0).strong());
                    ui.label(egui::RichText::new(f.display().to_string()).small().weak());
                    if ui.add_enabled(!self.running(), egui::Button::new("Another file...")).clicked() {
                        self.pick_file();
                    }
                }
            });
        });
    }

    /// Help > About: logo, version and what this version opens.
    fn about_window(&mut self, ctx: &egui::Context) {
        let logo = self
            .logo
            .get_or_insert_with(|| {
                let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default();
                let image = egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
                ctx.load_texture("logo", image, Default::default())
            })
            .clone();
        let modal = egui::Modal::new(egui::Id::unique("about")).show(ctx, |ui| {
            ui.set_max_width(620.0);
            ui.horizontal(|ui| {
                ui.image((logo.id(), egui::vec2(72.0, 72.0)));
                ui.vertical(|ui| {
                    ui.label(egui::RichText::new("unlockit").size(22.0).strong());
                    ui.label(format!("Version {}", env!("CARGO_PKG_VERSION")));
                    ui.label(egui::RichText::new("Password recovery toolkit").weak());
                });
            });
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Supported files").strong());
            egui::Grid::new("formats").num_columns(2).spacing([16.0, 8.0]).striped(true).show(ui, |ui| {
                for (ext, what) in SUPPORTED {
                    ui.label(egui::RichText::new(*ext).monospace().strong());
                    ui.label(*what);
                    ui.end_row();
                }
            });
            ui.add_space(8.0);
            ui.label(egui::RichText::new("GPU: CUDA (NVIDIA) and OpenCL (AMD, Intel, NVIDIA); the CPU where a GPU cannot help").weak());
            ui.horizontal(|ui| {
                ui.label("Lechnio, GPL-3.0 -");
                ui.hyperlink("https://github.com/Lechnio/unlockit");
            });
            ui.add_space(6.0);
            ui.vertical_centered(|ui| ui.button("Close").clicked()).inner
        });
        if modal.inner || modal.should_close() {
            self.about = false;
        }
    }

    fn pick_file(&mut self) {
        if let Some(f) = rfd::FileDialog::new().add_filter("Encrypted files", FILE_TYPES).add_filter("All files", &["*"]).pick_file() {
            self.open(f);
        }
    }

    fn options(&mut self, ui: &mut egui::Ui) {
        ui.add_enabled_ui(!self.running(), |ui| {
            ui.horizontal(|ui| {
                ui.label("Attack:");
                ui.radio_value(&mut self.mode, Mode::Auto, "Automatic").on_hover_text(
                    "Digits, then letters, then everything, the cheapest first; a PDF with a 40-bit key gets its key searched",
                );
                ui.radio_value(&mut self.mode, Mode::Mask, "Characters");
                ui.radio_value(&mut self.mode, Mode::Dictionary, "Dictionary");
            });
            match self.mode {
                Mode::Auto => {
                    ui.label(egui::RichText::new("Nothing to set: press Start.").weak());
                }
                Mode::Mask => {
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.digits, "0-9");
                        ui.checkbox(&mut self.lower, "a-z");
                        ui.checkbox(&mut self.upper, "A-Z");
                        ui.checkbox(&mut self.symbols, "symbols");
                    });
                    ui.horizontal(|ui| {
                        ui.label("Own characters:");
                        ui.add(egui::TextEdit::singleline(&mut self.custom).hint_text("e.g. abc123 (replaces the boxes)").desired_width(220.0));
                    });
                    ui.horizontal(|ui| {
                        ui.label("Length from");
                        ui.add(egui::DragValue::new(&mut self.min).range(1..=crate::Mask::MAX_LEN));
                        ui.label("to");
                        ui.add(egui::DragValue::new(&mut self.max).range(1..=crate::Mask::MAX_LEN));
                    });
                    self.max = self.max.max(self.min);
                }
                Mode::Dictionary => {
                    ui.horizontal(|ui| {
                        let shown = self.wordlist.as_ref().map(|w| w.display().to_string()).unwrap_or_else(|| "no word list chosen".into());
                        ui.label(shown);
                        if ui.button("Choose...").clicked()
                            && let Some(w) = rfd::FileDialog::new().add_filter("Word lists", &["txt", "lst", "dic"]).add_filter("All files", &["*"]).pick_file()
                        {
                            self.wordlist = Some(w);
                        }
                    });
                    ui.label(egui::RichText::new("One word per line; common variations (Capitals, digits at the end...) are tried too. A .txt dropped now becomes the list.").weak());
                }
            }
            ui.collapsing("Advanced", |ui| {
                ui.checkbox(&mut self.cpu, "CPU only (for testing - the GPU is much faster)");
                ui.checkbox(&mut self.restart, "Start over (ignore the saved position)");
            });
        });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let ready = self.file.is_some() && self.can_crack && !(self.mode == Mode::Dictionary && self.wordlist.is_none());
            if self.running() {
                if ui.add(egui::Button::new(egui::RichText::new("Stop").size(18.0)).min_size([120.0, 34.0].into())).clicked() {
                    self.stop();
                }
            } else if ui.add_enabled(ready, egui::Button::new(egui::RichText::new("Start").size(18.0)).min_size([120.0, 34.0].into())).clicked() {
                self.start(false);
            }
            if let Some(hash) = &self.hash
                && ui.button("Copy hash").on_hover_text("For hashcat or John the Ripper on another computer").clicked()
            {
                ui.ctx().copy_text(hash.clone());
            }
        });
        if self.running() {
            match crate::log::latest() {
                Some(p) if p.total > 0 => {
                    let fraction = (p.done as f64 / p.total as f64) as f32;
                    let speed = if p.speed > 0.0 { format!("{} H/s", crate::log::num(p.speed as u128)) } else { "measuring speed...".into() };
                    let left = if p.remaining.is_finite() { format!(", about {} left", crate::log::dur(p.remaining)) } else { String::new() };
                    ui.add(egui::ProgressBar::new(fraction).text(format!("{:.2}% - {speed}{left}", 100.0 * fraction)));
                }
                _ => {
                    ui.add(egui::ProgressBar::new(0.0).animate(true).text("starting..."));
                }
            }
        }
        match &self.ended {
            Some(Ended::Found(found)) if !found.is_empty() => {
                let found = found.clone();
                egui::Frame::group(ui.style()).fill(ui.visuals().extreme_bg_color).inner_margin(12.0).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Found:").size(18.0));
                        ui.label(egui::RichText::new(&found).size(22.0).strong().monospace());
                        if ui.button("Copy").clicked() {
                            ui.ctx().copy_text(found.clone());
                        }
                    });
                });
            }
            Some(Ended::Found(_)) => {
                ui.label(egui::RichText::new("Done - see the log below.").size(16.0));
            }
            Some(Ended::Unlocked) => {
                ui.label(egui::RichText::new("The document opens without a password: its restrictions are removed.").size(16.0));
            }
            Some(Ended::NotFound) => {
                ui.label(egui::RichText::new("Not found in this range. Try more characters, longer passwords or a dictionary.").size(16.0));
            }
            Some(Ended::Stopped) => {
                ui.label(egui::RichText::new("Stopped. Start again to go on from where it stopped.").size(16.0));
            }
            Some(Ended::Failed) => {
                ui.label(egui::RichText::new("Something went wrong - see the log below.").size(16.0));
            }
            None => {}
        }
        if let Some(path) = self.unlocked.clone() {
            egui::Frame::group(ui.style()).inner_margin(10.0).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(egui::RichText::new("Unlocked copy - no password, no restrictions:").strong());
                ui.label(path.display().to_string());
                ui.horizontal(|ui| {
                    if ui.button("Show in folder").clicked() {
                        show_in_folder(&path);
                    }
                    if matches!(self.ended, Some(Ended::Unlocked))
                        && ui.button("Also find the owner password").on_hover_text("Not needed to edit or print the copy").clicked()
                    {
                        self.start(true);
                    }
                });
            });
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = root.ctx().clone();
        let ctx = &ctx;
        self.poll();
        for dropped in ctx.input(|i| i.raw.dropped_files.clone()) {
            let path = dropped.path().to_path_buf();
            if path.as_os_str().is_empty() {
                continue;
            }
            let is_list = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("txt"));
            if self.mode == Mode::Dictionary && is_list {
                self.wordlist = Some(path);
            } else if !self.running() {
                self.open(path);
            }
        }
        // closing during a search: stop it first, so its position is saved
        if ctx.input(|i| i.viewport().close_requested()) && self.running() {
            self.closing = true;
            self.stop();
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        if self.closing && !self.running() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        egui::Panel::top("menu").show(root, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.add_enabled(!self.running(), egui::Button::new("Open...")).clicked() {
                        self.pick_file();
                    }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
                ui.menu_button("Help", |ui| {
                    if ui.button("About...").clicked() {
                        self.about = true;
                    }
                });
            });
        });
        if self.about {
            self.about_window(ctx);
        }
        egui::CentralPanel::default_margins().show(root, |ui| {
            self.drop_zone(ui, ctx);
            if !self.analysis.is_empty() {
                ui.add_space(6.0);
                egui::Frame::group(ui.style()).inner_margin(10.0).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    for line in &self.analysis {
                        ui.add(egui::Label::new(egui::RichText::new(line).small()).wrap());
                    }
                });
            }
            ui.add_space(8.0);
            self.options(ui);
            ui.add_space(8.0);
            self.controls(ui);
            if !self.log.is_empty() {
                ui.add_space(6.0);
                ui.collapsing("Log", |ui| {
                    egui::ScrollArea::vertical().stick_to_bottom(true).max_height(ui.available_height().max(160.0)).show(ui, |ui| {
                        for line in &self.log {
                            ui.add(egui::Label::new(egui::RichText::new(line).small()).wrap());
                        }
                    });
                });
            }
        });
        if self.running() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }
}
