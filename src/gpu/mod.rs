// Author: Lechnio (https://github.com/Lechnio)
//! GPU cracking. Mask attack on every suitable GPU at once; every GPU hit is
//! confirmed on the CPU. NVIDIA GPUs run on CUDA when it is available and on
//! OpenCL otherwise; all other GPUs run on OpenCL. Both drivers are loaded at
//! run time, nothing needs to be installed.
//!
//! - `queue`: the keyspace split into batches the devices take in turn
//! - `worker`: one device: the batch pipeline and confirming its hits
//! - `engine`: what the pipeline needs from a GPU API; `opencl`, `cuda` provide it
//! - `formats`: each format's kernel and arguments

mod cuda;
mod engine;
mod formats;
mod limits;
mod opencl;
mod queue;
mod worker;

use crate::archive::Kind;
use crate::candidates::Mask;
use crate::log::Progress;
use crate::state::{Control, Outcome, Resume};
use formats::KernelSpec;
use limits::{KDF_MAX_PW, SEVENZIP_MAX_SALT};
use queue::WorkQueue;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;
use worker::{Worker, WorkerCtx};

type R<T> = Result<T, String>;

/// Which GPU API to use.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, clap::ValueEnum)]
pub enum Api {
    /// CUDA for NVIDIA GPUs (OpenCL if CUDA is unavailable), OpenCL for the others
    #[default]
    Auto,
    /// CUDA only
    Cuda,
    /// OpenCL only
    Opencl,
}

/// Why this attack cannot run on the GPU, or `None` if it can.
pub fn unsupported_reason(kind: &Kind, mask: &Mask) -> Option<&'static str> {
    match kind {
        Kind::RarOld(_) => Some("the old RAR ciphers (1.5, 2.0) are checked on the CPU only"),
        Kind::Pdf(p) if p.r >= 5 && mask.max > crate::pdf::GPU_MAX_PW_AES256 => {
            Some("the AES-256 PDF kernels handle passwords up to 32 characters")
        }
        Kind::Pdf(_) | Kind::PdfKey(_) => None,
        Kind::Rar5 { .. } | Kind::ZipAes { .. } => None,
        Kind::ZipCrypto { files } => zipcrypto_unsupported(files),
        Kind::ZipSes(_) => Some("PKWARE Strong Encryption is checked on the CPU"),
        Kind::Rar3Hp { .. } | Kind::Rar3File { .. } | Kind::SevenZip(_) if !mask.charset.is_ascii() => {
            Some("the kernel converts the password to UTF-16 for ASCII only")
        }
        Kind::Rar3Hp { .. } | Kind::Rar3File { .. } | Kind::SevenZip(_) if mask.max > KDF_MAX_PW => {
            Some("the kernel handles passwords up to 16 characters")
        }
        Kind::SevenZip(sz) if sz.cycles < 6 || sz.cycles > 30 || sz.salt.len() > SEVENZIP_MAX_SALT => {
            Some("unusual 7z key derivation settings")
        }
        Kind::Rar3Hp { .. } | Kind::Rar3File { .. } | Kind::SevenZip(_) => None,
    }
}

/// The GPU filters a ZipCrypto test file by its check bytes and its method's
/// stream start; the CPU unpacks what passes, which it can do for only so many.
fn zipcrypto_unsupported(files: &[crate::archive::ZcFile]) -> Option<&'static str> {
    use crate::archive::zip_methods::{GpuFilter, gpu_filter, probe};
    let test = &files[0];
    match gpu_filter(test.method) {
        GpuFilter::Stored | GpuFilter::Deflate { .. } => None,
        GpuFilter::Probe { .. } if test.data.len() < formats::HEADER_LEN + probe(test.method, test.unp_size).len() => {
            Some("the test file is too short for its compression method")
        }
        GpuFilter::Probe { strong: true } => None,
        // each further file's check byte passes 1 in 256
        GpuFilter::Probe { strong: false } if files.len() >= 2 => None,
        GpuFilter::Probe { strong: false } => {
            Some("the only encrypted file's compression method (PPMd or legacy) rejects too few passwords for the GPU")
        }
        GpuFilter::None => Some("the test file uses a compression method only the CPU can check"),
    }
}

pub fn run_mask(kind: &Kind, mask: &Mask, api: Api, ctl: &Control, resume: Option<Resume>) -> R<Outcome> {
    run_on(&select_devices(api)?, kind, mask, ctl, resume)
}

/// Every device pulls batches from one shared queue, so a faster card simply
/// takes more of them. A device always finishes the batch it took, so after
/// all of them stop, everything before the queue's cursor has been tested.
fn run_on(gpus: &[Gpu], kind: &Kind, mask: &Mask, ctl: &Control, resume: Option<Resume>) -> R<Outcome> {
    let total = mask.total();
    crate::info!("GPU mode: mask attack, {} combinations, length {}-{}", crate::log::num(total), mask.min, mask.max);

    let per_item = candidates_per_item(kind, mask);
    let queue = WorkQueue::new(mask, per_item, resume);
    let tested = AtomicU64::new(0);
    let found: Mutex<Option<String>> = Mutex::new(None);
    let quit = AtomicBool::new(false);
    let mut progress = Progress::new(mask.workload(|len| kind.cost_of_length(len)), queue.skipped);
    let spec = KernelSpec::for_kind(kind);

    let wctx = WorkerCtx { kind, mask, queue: &queue, tested: &tested, found: &found, ctl, quit: &quit };
    let results: Vec<R<()>> = thread::scope(|s| {
        let (wctx, spec) = (&wctx, &spec);
        let workers: Vec<_> = gpus
            .iter()
            .map(|gpu| {
                s.spawn(move || {
                    let r = gpu.run(spec, per_item, wctx);
                    if r.is_err() {
                        wctx.quit.store(true, Ordering::Relaxed);
                    }
                    r
                })
            })
            .collect();
        while workers.iter().any(|w| !w.is_finished()) {
            thread::sleep(Duration::from_millis(200));
            progress.update(queue.skipped + tested.load(Ordering::Relaxed) as u128);
        }
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });

    if let Some(pw) = found.into_inner().unwrap() {
        return Ok(Outcome::Found(pw));
    }
    results.into_iter().collect::<R<Vec<()>>>()?;
    Ok(match queue.position() {
        Some(at) => Outcome::Stopped(at),
        None => Outcome::Exhausted,
    })
}

/// The ZipCrypto and the fast PDF kernels try every last character of a prefix themselves.
fn candidates_per_item(kind: &Kind, mask: &Mask) -> u64 {
    match kind {
        Kind::ZipCrypto { .. } | Kind::PdfKey(_) => mask.charset.len() as u64,
        Kind::Pdf(p) if p.r <= 5 => mask.charset.len() as u64,
        _ => 1,
    }
}

/// A GPU and the API that drives it.
#[derive(Clone)]
enum Gpu {
    /// An NVIDIA GPU on CUDA. With the same GPU's OpenCL device (--gpu-api
    /// auto), a short test picks the faster of the two for the kernel, and
    /// OpenCL takes over if CUDA fails to start.
    Cuda { device: cuda::Device, opencl: Option<opencl3::device::Device> },
    OpenCl(opencl3::device::Device),
}

impl Gpu {
    fn describe(&self) -> String {
        match self {
            Gpu::Cuda { device, .. } => device.describe(),
            Gpu::OpenCl(d) => opencl::describe(d),
        }
    }

    fn integrated(&self) -> bool {
        matches!(self, Gpu::OpenCl(d) if opencl::is_integrated(d))
    }

    fn score(&self) -> u64 {
        match self {
            Gpu::OpenCl(d) => d.max_compute_units().unwrap_or(0) as u64 * d.max_clock_frequency().unwrap_or(0) as u64,
            Gpu::Cuda { .. } => u64::MAX,
        }
    }

    /// Opens the GPU with the format's kernel and runs batches until the queue
    /// is empty or the search ends.
    fn run(&self, spec: &KernelSpec, per_item: u64, c: &WorkerCtx) -> R<()> {
        let (max_batch, result_words) = worker::result_layout(spec.returns_keys, per_item);
        let charset = &c.mask.charset;
        let open_opencl = |d: &opencl3::device::Device| opencl::OpenClEngine::open(d, spec, charset, result_words);
        let run = |engine| Worker::new(engine, spec.returns_keys, max_batch).run(c);
        match self {
            Gpu::OpenCl(d) => run(open_opencl(d)?),
            Gpu::Cuda { device, opencl: None } => cuda::CudaEngine::open(device, spec, charset, result_words)
                .map_err(|e| format!("CUDA: {e}"))
                .and_then(|engine| Worker::new(engine, spec.returns_keys, max_batch).run(c)),
            Gpu::Cuda { device, opencl: Some(d) } => match cuda::CudaEngine::open(device, spec, charset, result_words) {
                Err(e) => {
                    crate::warn!("CUDA could not start on {} ({e}) - using OpenCL", device.describe());
                    run(open_opencl(d)?)
                }
                Ok(mut on_cuda) => {
                    let Ok(mut on_opencl) = open_opencl(d) else {
                        return Worker::new(on_cuda, spec.returns_keys, max_batch).run(c);
                    };
                    // Which compiles this kernel better differs by kernel and driver: measure.
                    let (cuda_faster, ratio) = worker::first_is_faster(&mut on_cuda, &mut on_opencl, c.mask.min.max(1), max_batch)?;
                    crate::info!(
                        "Speed test on {}: CUDA {:+.1}% vs OpenCL - using {}",
                        device.describe(),
                        100.0 * (ratio - 1.0),
                        if cuda_faster { "CUDA" } else { "OpenCL" }
                    );
                    if cuda_faster {
                        drop(on_opencl);
                        Worker::new(on_cuda, spec.returns_keys, max_batch).run(c)
                    } else {
                        drop(on_cuda);
                        run(on_opencl)
                    }
                }
            },
        }
    }
}

/// All discrete GPUs; an integrated one only when there is nothing else, since
/// it would mostly compete with the CPU threads that confirm the hits.
fn select_devices(api: Api) -> R<Vec<Gpu>> {
    let all = available_gpus(api)?;
    let discrete: Vec<Gpu> = all.iter().filter(|g| !g.integrated()).cloned().collect();
    let chosen = if discrete.is_empty() { all.iter().max_by_key(|g| g.score()).cloned().into_iter().collect() } else { discrete };
    for g in &chosen {
        crate::info!("GPU: {}", g.describe());
    }
    if all.len() > chosen.len() {
        crate::info!("Using {} of {} GPU devices (integrated ones are skipped next to discrete ones)", chosen.len(), all.len());
    }
    Ok(chosen)
}

/// Every GPU with the API it will run on.
fn available_gpus(api: Api) -> R<Vec<Gpu>> {
    let cl = if api == Api::Cuda { Ok(vec![]) } else { opencl::devices() };
    let cu = if api == Api::Opencl { Ok(vec![]) } else { cuda::devices() };
    let gpus = match api {
        Api::Opencl => cl?.into_iter().map(Gpu::OpenCl).collect(),
        Api::Cuda => cu
            .map_err(|e| format!("CUDA cannot be used: {e}. Use --gpu-api auto or opencl."))?
            .into_iter()
            .map(|device| Gpu::Cuda { device, opencl: None })
            .collect(),
        Api::Auto => {
            let cl = cl.unwrap_or_default();
            let any_nvidia_opencl = cl.iter().any(opencl::is_nvidia);
            let mut cu: Vec<Option<cuda::Device>> = match cu {
                Ok(devices) => devices.into_iter().map(Some).collect(),
                Err(e) => {
                    if any_nvidia_opencl {
                        crate::info!("CUDA not available ({e}) - NVIDIA GPUs run on OpenCL");
                    }
                    vec![]
                }
            };
            let mut gpus: Vec<Gpu> = cl
                .into_iter()
                .map(|d| {
                    let same = opencl::pci_location(&d).and_then(|at| cu.iter_mut().find(|c| c.as_ref().is_some_and(|c| c.pci == at))?.take());
                    match same {
                        Some(device) => Gpu::Cuda { device, opencl: Some(d) },
                        None => Gpu::OpenCl(d),
                    }
                })
                .collect();
            // NVIDIA GPUs without an OpenCL driver; with one, an unmatched
            // CUDA device may be a GPU already listed
            if !any_nvidia_opencl {
                gpus.extend(cu.into_iter().flatten().map(|device| Gpu::Cuda { device, opencl: None }));
            }
            gpus
        }
    };
    if gpus.is_empty() {
        return Err("no GPU found (neither CUDA nor OpenCL)".into());
    }
    Ok(gpus)
}

/// Whether this API can run on this computer (for the tests).
#[cfg(test)]
pub fn available(api: Api) -> bool {
    available_gpus(api).is_ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Writes what the OpenCL driver compiled the kernels to (PTX on NVIDIA)
    /// to $KERNEL_DUMP, for inspecting the generated instructions.
    #[test]
    #[ignore]
    fn dump_compiled_kernels() {
        use opencl3::context::Context;
        use opencl3::program::Program;
        let out = std::env::var("KERNEL_DUMP").expect("set KERNEL_DUMP to the output file");
        let device = *opencl::devices().unwrap().first().expect("no GPU");
        let ctx = Context::from_device(&device).unwrap();
        let program = Program::create_and_build_from_source(&ctx, opencl::SRC, &opencl::build_options()).unwrap();
        std::fs::write(out, &program.get_binaries().unwrap()[0]).unwrap();
    }

    /// When CUDA fails to start, the same GPU carries on through OpenCL.
    pub fn run_with_broken_cuda(kind: &Kind, mask: &Mask, ctl: &Control) -> R<Outcome> {
        let gpu = available_gpus(Api::Auto)?
            .into_iter()
            .find_map(|g| match g {
                Gpu::Cuda { device, opencl: Some(cl) } => Some(Gpu::Cuda { device: device.unusable(), opencl: Some(cl) }),
                _ => None,
            })
            .ok_or("no NVIDIA GPU with both CUDA and OpenCL")?;
        run_on(&[gpu], kind, mask, ctl, None)
    }

    /// The multi-device path, exercised with the first GPU opened twice.
    pub fn run_on_two_contexts(kind: &Kind, mask: &Mask, api: Api, ctl: &Control) -> R<Outcome> {
        let first = available_gpus(api)?.swap_remove(0);
        run_on(&[first.clone(), first], kind, mask, ctl, None)
    }
}
