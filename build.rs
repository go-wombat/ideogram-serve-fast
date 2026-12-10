// Compiles the CUDA kernels with nvcc into one static library and links CUDA's runtime and cuBLASLt.
use std::{env, path::PathBuf, process::Command, thread};

fn main() {
    let cutlass = PathBuf::from(env::var_os("CUTLASS").expect("Set CUTLASS to the CUTLASS checkout"));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // IG_ARCH lists the GPUs to build for (Ampere to Blackwell by default; e.g. IG_ARCH=120 for one). The FP8
    // CUTLASS kernels in gemm.cu need the "a" architecture sm_120a and are built for it alone; other GPUs use
    // the BF16 path.
    let archs = env::var("IG_ARCH").unwrap_or_else(|_| "80,86,89,90,100,120".into());
    println!("cargo:rerun-if-env-changed=IG_ARCH");
    println!("cargo:rerun-if-env-changed=IG_PTXAS_VERBOSE");
    println!("cargo:rerun-if-changed=cuda/common.cuh");
    const SOURCES: [&str; 5] = ["ops.cu", "attention.cu", "attention8.cu", "gemm.cu", "vae.cu"];
    let jobs: Vec<_> = SOURCES
        .iter()
        .map(|source| {
            println!("cargo:rerun-if-changed=cuda/{source}");
            let obj = out.join(format!("{source}.o"));
            let cutlass = cutlass.clone();
            let gencode: Vec<String> = if *source == "gemm.cu" || *source == "attention8.cu" {
                vec!["-gencode=arch=compute_120a,code=sm_120a".into()]
            } else {
                archs.split(',').map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}", a = a.trim())).collect()
            };
            thread::spawn(move || {
                let mut nvcc = Command::new("nvcc");
                nvcc.args(&gencode)
                    .args(["--threads", "0", "-std=c++17", "-O3", "--expt-relaxed-constexpr", "-Xcompiler=-fPIC", "-I"])
                    .arg(cutlass.join("include"))
                    .arg("-I")
                    .arg(cutlass.join("tools/util/include"));
                if env::var("IG_PTXAS_VERBOSE").is_ok() {
                    nvcc.arg("-Xptxas=-v");
                }
                let status = nvcc.arg("-c").arg(format!("cuda/{source}")).arg("-o").arg(&obj).status();
                assert!(status.expect("run nvcc").success(), "nvcc failed for {source}");
                obj
            })
        })
        .collect();
    let objects: Vec<PathBuf> = jobs.into_iter().map(|j| j.join().unwrap()).collect();
    let lib = out.join("libigcuda.a");
    let _ = std::fs::remove_file(&lib);
    let status = Command::new("ar").arg("crs").arg(&lib).args(&objects).status().expect("run ar");
    assert!(status.success());
    let cuda_lib = env::var("CUDA_LIB").unwrap_or_else(|_| "/usr/local/cuda/lib64".into());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={cuda_lib}");
    println!("cargo:rustc-link-lib=static=igcuda");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
