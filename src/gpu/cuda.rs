// Author: Lechnio (https://github.com/Lechnio)
//! The CUDA backend for NVIDIA GPUs. The kernels were compiled to PTX when
//! unlockit was built (build.rs); the driver (nvcuda.dll, loaded at run time)
//! turns it into code for the GPU. Without the driver or the PTX, or if
//! anything here fails, the GPU is driven through OpenCL instead.

use super::R;
use super::engine::Engine;
use super::formats::{Arg, KernelSpec};
use super::queue::Start;
use cudarc::driver::sys::{CUdevice_attribute, CUfunction_attribute};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, result};
use cudarc::nvrtc::Ptx;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

/// Empty when the build had no NVRTC.
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));
/// Threads per block unless the kernel asks for fewer (__launch_bounds__).
const BLOCK: u32 = 256;

#[derive(Clone)]
pub(super) struct Device {
    ordinal: usize,
    name: String,
    multiprocessors: u32,
    mhz: u32,
    /// PCI (bus, device), to tell which OpenCL device is the same GPU.
    pub pci: (i32, i32),
}

impl Device {
    pub fn describe(&self) -> String {
        format!("{} (CUDA, {} multiprocessors, {} MHz)", self.name, self.multiprocessors, self.mhz)
    }

    /// The same device under an ordinal the driver does not have: CUDA fails to start on it.
    #[cfg(test)]
    pub fn unusable(&self) -> Device {
        Device { ordinal: 9999, ..self.clone() }
    }
}

/// Every CUDA GPU, or why CUDA cannot be used.
pub(super) fn devices() -> R<Vec<Device>> {
    if PTX.is_empty() {
        return Err("this build has no CUDA kernels (it was built without NVRTC, see scripts/cargo.cmd)".into());
    }
    // SAFETY: only checks whether the driver library can be loaded.
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Err("no NVIDIA CUDA driver".into());
    }
    guarded(|| {
        result::init().map_err(|e| e.to_string())?;
        let count = result::device::get_count().map_err(|e| e.to_string())?;
        (0..count).map(device).collect()
    })
}

fn device(ordinal: i32) -> R<Device> {
    let dev = result::device::get(ordinal).map_err(|e| e.to_string())?;
    // SAFETY: `dev` is a valid device handle from the driver.
    let attr = |a| unsafe { result::device::get_attribute(dev, a) }.map_err(|e| e.to_string());
    Ok(Device {
        ordinal: ordinal as usize,
        name: result::device::get_name(dev).map_err(|e| e.to_string())?,
        multiprocessors: attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32,
        mhz: attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)? as u32 / 1000,
        pci: (attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)?, attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)?),
    })
}

/// Runs driver code, turning a panic of the bindings (e.g. a function missing
/// from an old driver) into an error, so the caller can fall back to OpenCL.
fn guarded<T>(f: impl FnOnce() -> R<T>) -> R<T> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("the CUDA driver failed".into()))
}

enum CuArg {
    U32(u32),
    U64(u64),
    Bytes(CudaSlice<u8>),
    Words(CudaSlice<u32>),
}

pub(super) struct CudaEngine {
    stream: Arc<CudaStream>,
    function: CudaFunction,
    block: u32,
    charset: CudaSlice<u8>,
    charset_len: u32,
    args: Vec<CuArg>,
    result: CudaSlice<u32>,
    returns_keys: bool,
    items_per_thread: u64,
    multiprocessors: u64,
    _module: Arc<CudaModule>,
}

impl CudaEngine {
    pub fn open(dev: &Device, spec: &KernelSpec, charset: &[u8], result_words: usize) -> R<Self> {
        guarded(|| Self::open_unguarded(dev, spec, charset, result_words).map_err(|e| e.to_string()))
    }

    fn open_unguarded(dev: &Device, spec: &KernelSpec, charset: &[u8], result_words: usize) -> Result<Self, cudarc::driver::DriverError> {
        let ctx = CudaContext::new(dev.ordinal)?;
        // SAFETY: one stream per context, so the bookkeeping events are not needed.
        unsafe { ctx.disable_event_tracking() };
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let function = module.load_function(spec.name)?;
        let stream = ctx.new_stream()?;
        let max = function.get_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)? as u32;
        let upload_bytes = |b: &[u8]| if b.is_empty() { stream.alloc_zeros::<u8>(1) } else { stream.clone_htod(b) };
        let args = spec
            .args
            .iter()
            .map(|a| {
                Ok(match a {
                    Arg::U32(v) => CuArg::U32(*v),
                    Arg::U64(v) => CuArg::U64(*v),
                    Arg::Bytes(b) => CuArg::Bytes(upload_bytes(b)?),
                    Arg::Words(w) => CuArg::Words(stream.clone_htod(w)?),
                })
            })
            .collect::<Result<Vec<_>, cudarc::driver::DriverError>>()?;
        Ok(CudaEngine {
            block: (BLOCK.min(max) / 32 * 32).max(32),
            charset: upload_bytes(charset)?,
            charset_len: charset.len() as u32,
            result: stream.alloc_zeros::<u32>(result_words)?,
            args,
            stream,
            function,
            returns_keys: spec.returns_keys,
            items_per_thread: spec.items_per_thread,
            multiprocessors: dev.multiprocessors as u64,
            _module: module,
        })
    }
}

impl Engine for CudaEngine {
    fn compute_units(&self) -> u64 {
        self.multiprocessors
    }

    fn launch(&mut self, len: usize, start: Start, items: u64) -> R<()> {
        if !self.returns_keys {
            self.stream.memset_zeros(&mut self.result.slice_mut(0..1)).map_err(|e| e.to_string())?;
        }
        let len = len as u32;
        let config = LaunchConfig { grid_dim: (items.div_ceil(self.items_per_thread).div_ceil(self.block as u64) as u32, 1, 1), block_dim: (self.block, 1, 1), shared_mem_bytes: 0 };
        let mut launch = self.stream.launch_builder(&self.function);
        launch.arg(&self.charset).arg(&self.charset_len).arg(&len);
        launch.arg(&start.lo).arg(&start.mid).arg(&start.hi).arg(&start.digits).arg(&items);
        for arg in &self.args {
            match arg {
                CuArg::U32(v) => launch.arg(v),
                CuArg::U64(v) => launch.arg(v),
                CuArg::Bytes(b) => launch.arg(b),
                CuArg::Words(w) => launch.arg(w),
            };
        }
        launch.arg(&mut self.result);
        // SAFETY: the arguments match the kernel's parameters (KernelSpec keeps their order).
        unsafe { launch.launch(config) }.map(|_| ()).map_err(|e| e.to_string())
    }

    fn finish(&mut self) -> R<()> {
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    fn read(&mut self, offset: usize, out: &mut [u32]) -> R<()> {
        let view = self.result.slice(offset..offset + out.len());
        self.stream.memcpy_dtoh(&view, out).map_err(|e| e.to_string())
    }
}
