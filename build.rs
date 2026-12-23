// Author: Lechnio (https://github.com/Lechnio)
//! Build steps: compiles signatures.toml into a Rust table (see
//! src/signature_compile.rs), the GPU kernels into CUDA PTX when NVRTC is
//! available, and embeds the program icon into unlockit.exe (Windows only).

#[path = "src/signature_compile.rs"]
mod signature_compile;

#[path = "src/gpu/limits.rs"]
mod limits;

use std::path::Path;

const SIGNATURES: &str = "signatures.toml";
const KERNEL_PRELUDE: &str = "src/kernel_prelude.h";
const KERNELS: &str = "src/kernels.cl";
/// The oldest GPU generation the PTX targets (Maxwell); the driver compiles it for the GPU it runs on.
const CUDA_ARCH: &str = "compute_52";

fn main() {
    println!("cargo:rerun-if-changed={SIGNATURES}");
    println!("cargo:rerun-if-changed=src/signature_compile.rs");
    println!("cargo:rerun-if-changed=assets/unlockit.rc");
    println!("cargo:rerun-if-changed=assets/icon.ico");

    let source = std::fs::read_to_string(SIGNATURES).unwrap_or_else(|e| panic!("cannot read {SIGNATURES}: {e}"));
    let code = signature_compile::compile(&source).unwrap_or_else(|e| panic!("\n\n{SIGNATURES}: {e}\n\n"));
    write_if_changed("signatures.rs", code.as_bytes());

    write_if_changed("kernels.ptx", cuda_kernels().as_bytes());

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile("assets/unlockit.rc", embed_resource::NONE).manifest_optional().unwrap();
    }
}

/// The kernels as CUDA PTX, or nothing when NVRTC (CUDA Toolkit, or the pip
/// package nvidia-cuda-nvrtc-cu12) is not on the PATH: CUDA is an extra, the
/// GPU then runs on OpenCL.
fn cuda_kernels() -> String {
    println!("cargo:rerun-if-changed={KERNEL_PRELUDE}");
    println!("cargo:rerun-if-changed={KERNELS}");
    println!("cargo:rerun-if-changed=src/gpu/limits.rs");
    println!("cargo:rerun-if-env-changed=PATH");

    println!("cargo:rerun-if-env-changed=REQUIRE_CUDA");

    // SAFETY: only checks whether the library can be loaded.
    if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
        // release builds (CI) set REQUIRE_CUDA so that they cannot ship without CUDA by accident
        if std::env::var_os("REQUIRE_CUDA").is_some() {
            panic!("\n\nREQUIRE_CUDA is set but NVRTC is not on the PATH\n\n");
        }
        println!("cargo:warning=NVRTC not found on the PATH: built without CUDA kernels, NVIDIA GPUs will use OpenCL");
        return String::new();
    }
    let read = |path: &str| std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let source = format!("{}\n{}", read(KERNEL_PRELUDE), read(KERNELS));
    let mut options = limits::kernel_defines();
    // source lines in the profiler (no effect on the code)
    options.push("-lineinfo".into());
    let opts = cudarc::nvrtc::CompileOptions { arch: Some(CUDA_ARCH), options, ..Default::default() };
    match cudarc::nvrtc::compile_ptx_with_opts(source, opts) {
        Ok(ptx) => ptx.to_src(),
        Err(e) => panic!("\n\nCUDA kernels failed to compile:\n{e:?}\n\n"),
    }
}

/// Rewrites a generated file only when it changes, so the crate is not rebuilt for nothing.
fn write_if_changed(name: &str, content: &[u8]) {
    let path = Path::new(&std::env::var("OUT_DIR").unwrap()).join(name);
    if std::fs::read(&path).ok().as_deref() != Some(content) {
        std::fs::write(path, content).unwrap();
    }
}
