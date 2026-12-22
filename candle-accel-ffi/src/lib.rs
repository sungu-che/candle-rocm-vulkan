//! C ABI and high-level helpers for accelerated matmul from Python/ctypes.
//!
//! The Python package in `python/candle_accel` loads the cdylib built from this
//! crate.  It intentionally exposes a small, stable surface: backend discovery,
//! an accelerated f32 matmul, and a deterministic matmul benchmark.  No Python
//! object ever crosses the FFI boundary.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use candle_core::{Device, Tensor};
use serde::Serialize;
use serde_json::{json, Value};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const BACKENDS: [&str; 4] = ["cpu", "cuda", "rocm", "vulkan"];

#[derive(Debug, Clone, Serialize)]
pub struct MatmulReport {
    pub requested_backend: String,
    pub backend: String,
    pub device: String,
    pub device_type: String,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub iters: usize,
    pub warmup: usize,
    pub elapsed_ms_per_iter: f64,
    pub gflops: f64,
    pub max_abs_err: Option<f64>,
    pub checksum: f64,
    pub verified: bool,
}

fn device_label(device: &Device) -> String {
    match device.location() {
        candle_core::DeviceLocation::Cpu => "cpu".to_string(),
        candle_core::DeviceLocation::Cuda { gpu_id } => format!("cuda:{gpu_id}"),
        candle_core::DeviceLocation::Rocm { gpu_id } => format!("rocm:{gpu_id}"),
        candle_core::DeviceLocation::Vulkan { gpu_id } => format!("vulkan:{gpu_id}"),
        candle_core::DeviceLocation::Metal { gpu_id } => format!("metal:{gpu_id}"),
        candle_core::DeviceLocation::OpenCl { gpu_id } => format!("opencl:{gpu_id}"),
    }
}

fn device_type(device: &Device) -> String {
    if device.is_cpu() {
        return "cpu".to_string();
    }
    if let Ok(vulkan) = device.as_vulkan_device() {
        return vulkan.device_type().to_string();
    }
    if device.is_cuda() || device.is_rocm() {
        return "discrete".to_string();
    }
    "unknown".to_string()
}

fn device_for(backend: &str) -> Result<Device, String> {
    match backend {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Device::new_cuda(0).map_err(|error| format!("cuda: {error}")),
        "rocm" => Device::new_rocm(0).map_err(|error| format!("rocm: {error}")),
        "vulkan" => Device::new_vulkan(0).map_err(|error| format!("vulkan: {error}")),
        "auto" => auto_device(),
        other => Err(format!(
            "unknown backend {other:?}; expected cpu|cuda|rocm|vulkan|auto"
        )),
    }
}

fn auto_device() -> Result<Device, String> {
    if cfg!(feature = "cuda") {
        if let Ok(device) = Device::new_cuda(0) {
            return Ok(device);
        }
    }
    if cfg!(feature = "rocm") {
        if let Ok(device) = Device::new_rocm(0) {
            return Ok(device);
        }
    }
    if cfg!(feature = "vulkan") {
        if let Ok(device) = Device::new_vulkan(0) {
            return Ok(device);
        }
    }
    Ok(Device::Cpu)
}

fn backend_runtime_info(backend: &str) -> Value {
    let compiled = match backend {
        "cpu" => true,
        "cuda" => cfg!(feature = "cuda"),
        "rocm" => cfg!(feature = "rocm"),
        "vulkan" => cfg!(feature = "vulkan"),
        _ => false,
    };
    if backend == "cpu" {
        return json!({"compiled": true, "available": true, "device_count": 1});
    }
    if !compiled {
        return json!({
            "compiled": false,
            "available": false,
            "device_count": 0,
            "error": format!("built without the {backend} feature"),
        });
    }
    let count = match backend {
        "cuda" => usize::from(Device::new_cuda(0).is_ok()),
        "rocm" => candle_core::rocm::device_count(),
        "vulkan" => {
            #[cfg(feature = "vulkan")]
            {
                candle_core::vulkan_backend::device_count().unwrap_or(0)
            }
            #[cfg(not(feature = "vulkan"))]
            {
                0
            }
        }
        _ => 0,
    };
    match device_for(backend) {
        Ok(device) => {
            let mut info = json!({
                "compiled": true,
                "available": true,
                "device_count": count.max(1),
                "device": device_label(&device),
            });
            if let Ok(vulkan) = device.as_vulkan_device() {
                info["name"] = json!(vulkan.name());
                info["device_type"] = json!(vulkan.device_type());
                info["native_kernels"] = json!(vulkan.native_kernels_enabled());
            }
            if let Ok(rocm) = device.as_rocm_device() {
                if let Ok(name) = rocm.name() {
                    info["name"] = json!(name);
                }
            }
            if let Some((major, minor)) = device.cuda_compute_capability() {
                info["compute_capability"] = json!(format!("{major}.{minor}"));
            }
            info
        }
        Err(error) => json!({
            "compiled": true,
            "available": false,
            "device_count": count,
            "error": error,
        }),
    }
}

pub fn backend_info() -> Value {
    let backends: serde_json::Map<String, Value> = BACKENDS
        .iter()
        .map(|backend| (backend.to_string(), backend_runtime_info(backend)))
        .collect();
    let auto = auto_device()
        .map(|device| device_label(&device))
        .unwrap_or_else(|error| format!("error: {error}"));
    json!({
        "schema": "candle_accel_backend_info_v1",
        "version": VERSION,
        "compiled_features": {
            "cuda": cfg!(feature = "cuda"),
            "rocm": cfg!(feature = "rocm"),
            "vulkan": cfg!(feature = "vulkan"),
        },
        "backends": backends,
        "auto_backend": auto,
    })
}

pub fn generated_inputs(m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let a = (0..m * k)
        .map(|index| ((index % 17) as f32 - 8.0) * 0.5)
        .collect();
    let b = (0..k * n)
        .map(|index| ((index % 13) as f32 - 6.0) * 0.25)
        .collect();
    (a, b)
}

fn cpu_reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>, String> {
    let cpu = Device::Cpu;
    let lhs = Tensor::from_slice(a, (m, k), &cpu).map_err(|error| error.to_string())?;
    let rhs = Tensor::from_slice(b, (k, n), &cpu).map_err(|error| error.to_string())?;
    let result = lhs.matmul(&rhs).map_err(|error| error.to_string())?;
    let rows = result.to_vec2::<f32>().map_err(|error| error.to_string())?;
    Ok(rows.into_iter().flatten().collect())
}

pub fn matmul_f32(
    requested_backend: &str,
    m: usize,
    k: usize,
    n: usize,
    iters: usize,
    warmup: usize,
    verify: bool,
    a: &[f32],
    b: &[f32],
    mut out: Option<&mut [f32]>,
) -> Result<MatmulReport, String> {
    if m == 0 || k == 0 || n == 0 {
        return Err("m, k and n must be positive".to_string());
    }
    if a.len() != m * k || b.len() != k * n {
        return Err(format!(
            "input length mismatch: a={} expected {}, b={} expected {}",
            a.len(),
            m * k,
            b.len(),
            k * n
        ));
    }
    if let Some(output) = out.as_deref() {
        if output.len() != m * n {
            return Err(format!(
                "output length mismatch: {} expected {}",
                output.len(),
                m * n
            ));
        }
    }
    let iters = iters.max(1);
    let device = device_for(requested_backend)?;
    let lhs = Tensor::from_slice(a, (m, k), &device).map_err(|error| error.to_string())?;
    let rhs = Tensor::from_slice(b, (k, n), &device).map_err(|error| error.to_string())?;

    for _ in 0..warmup {
        let _ = lhs.matmul(&rhs).map_err(|error| error.to_string())?;
    }
    device.synchronize().map_err(|error| error.to_string())?;
    let started = Instant::now();
    let mut result = None;
    for _ in 0..iters {
        result = Some(lhs.matmul(&rhs).map_err(|error| error.to_string())?);
    }
    device.synchronize().map_err(|error| error.to_string())?;
    let elapsed = started.elapsed().as_secs_f64() / iters as f64;
    let result = result.ok_or_else(|| "matmul did not run".to_string())?;
    let host = result
        .to_device(&Device::Cpu)
        .map_err(|error| error.to_string())?
        .to_vec2::<f32>()
        .map_err(|error| error.to_string())?;
    let flat: Vec<f32> = host.into_iter().flatten().collect();
    if let Some(output) = out.as_deref_mut() {
        output.copy_from_slice(&flat);
    }

    let mut max_abs_err = None;
    let mut verified = false;
    if verify {
        let reference = if device.is_cpu() {
            flat.clone()
        } else {
            cpu_reference(a, b, m, k, n)?
        };
        let mut max_error = 0f32;
        for (actual, expected) in flat.iter().zip(reference.iter()) {
            max_error = max_error.max((actual - expected).abs());
        }
        max_abs_err = Some(max_error as f64);
        verified = max_error <= 1e-3;
    }
    let checksum = flat.iter().map(|value| *value as f64).sum::<f64>() / flat.len() as f64;
    let elapsed_ms_per_iter = elapsed * 1e3;
    let gflops = 2.0 * m as f64 * k as f64 * n as f64 / elapsed / 1e9;
    Ok(MatmulReport {
        requested_backend: requested_backend.to_string(),
        backend: device_label(&device),
        device: device_label(&device),
        device_type: device_type(&device),
        m,
        k,
        n,
        iters,
        warmup,
        elapsed_ms_per_iter,
        gflops,
        max_abs_err,
        checksum,
        verified,
    })
}

pub fn benchmark(
    requested_backend: &str,
    m: usize,
    k: usize,
    n: usize,
    iters: usize,
    warmup: usize,
    verify: bool,
) -> Result<MatmulReport, String> {
    let (a, b) = generated_inputs(m, k, n);
    matmul_f32(
        requested_backend,
        m,
        k,
        n,
        iters,
        warmup,
        verify,
        &a,
        &b,
        None,
    )
}

fn json_string(value: &Value) -> *mut c_char {
    let text = serde_json::to_string(value).unwrap_or_else(|error| {
        json!({"ok": false, "error": format!("json encode: {error}")}).to_string()
    });
    CString::new(text)
        .unwrap_or_else(|_| CString::new("{\"ok\":false,\"error\":\"nul in json\"}").unwrap())
        .into_raw()
}

fn error_string(message: impl Into<String>) -> *mut c_char {
    let message = message.into();
    CString::new(message)
        .unwrap_or_else(|_| CString::new("ffi error").unwrap())
        .into_raw()
}

/// Free a string returned by this library.
///
/// # Safety
/// `ptr` must be null or a pointer returned by one of the `candle_accel_*`
/// functions.  It must be freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn candle_accel_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(CString::from_raw(ptr));
    }
}

#[no_mangle]
pub extern "C" fn candle_accel_version() -> *mut c_char {
    error_string(VERSION)
}

#[no_mangle]
pub extern "C" fn candle_accel_backend_info_json() -> *mut c_char {
    match catch_unwind(|| backend_info()) {
        Ok(info) => json_string(&json!({"ok": true, "result": info})),
        Err(_) => json_string(&json!({"ok": false, "error": "panic in backend_info"})),
    }
}

/// Run a deterministic matmul benchmark and return JSON.
///
/// # Safety
/// `backend` must be a valid NUL-terminated UTF-8 string or null.
#[no_mangle]
pub unsafe extern "C" fn candle_accel_benchmark_json(
    backend: *const c_char,
    m: usize,
    k: usize,
    n: usize,
    iters: usize,
    warmup: usize,
    verify: i32,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let backend = if backend.is_null() {
            "auto"
        } else {
            CStr::from_ptr(backend).to_str().unwrap_or("auto")
        };
        benchmark(backend, m, k, n, iters, warmup, verify != 0)
    }));
    match result {
        Ok(Ok(report)) => json_string(&json!({"ok": true, "result": report})),
        Ok(Err(error)) => json_string(&json!({"ok": false, "error": error})),
        Err(_) => json_string(&json!({"ok": false, "error": "panic in benchmark"})),
    }
}

/// Accelerated f32 matmul.  Returns null on success, or an error string that
/// must be freed with `candle_accel_free_string`.
///
/// # Safety
/// `a` must point to `m*k` f32 values, `b` to `k*n`, and `out` (when non-null)
/// to `m*n` writable f32 values.  `backend` must be a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn candle_accel_matmul_f32(
    backend: *const c_char,
    m: usize,
    k: usize,
    n: usize,
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    iters: usize,
    warmup: usize,
    verify: i32,
    elapsed_ms_per_iter: *mut f64,
    max_abs_err: *mut f64,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if a.is_null() || b.is_null() {
            return Err("a and b must be non-null".to_string());
        }
        let backend = if backend.is_null() {
            "auto"
        } else {
            CStr::from_ptr(backend).to_str().unwrap_or("auto")
        };
        let a = std::slice::from_raw_parts(a, m * k);
        let b = std::slice::from_raw_parts(b, k * n);
        let out = if out.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts_mut(out, m * n))
        };
        let report = matmul_f32(backend, m, k, n, iters, warmup, verify != 0, a, b, out)?;
        if !elapsed_ms_per_iter.is_null() {
            *elapsed_ms_per_iter = report.elapsed_ms_per_iter;
        }
        if !max_abs_err.is_null() {
            *max_abs_err = report.max_abs_err.unwrap_or(f64::NAN);
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => std::ptr::null_mut(),
        Ok(Err(error)) => error_string(error),
        Err(_) => error_string("panic in matmul"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_matmul_matches_reference() {
        let (a, b) = generated_inputs(16, 32, 8);
        let mut out = vec![0f32; 16 * 8];
        let report =
            matmul_f32("cpu", 16, 32, 8, 2, 1, true, &a, &b, Some(&mut out)).expect("cpu matmul");
        assert!(report.verified);
        assert_eq!(report.max_abs_err, Some(0.0));
        assert_eq!(report.backend, "cpu");
        assert_eq!(out.len(), 16 * 8);
    }

    #[test]
    fn backend_info_has_all_backends() {
        let info = backend_info();
        assert_eq!(info["schema"], "candle_accel_backend_info_v1");
        for backend in BACKENDS {
            assert!(info["backends"].get(backend).is_some(), "missing {backend}");
        }
        assert_eq!(info["backends"]["cpu"]["available"], true);
    }

    #[test]
    fn auto_falls_back_to_cpu() {
        let report = benchmark("auto", 8, 8, 8, 1, 0, true).expect("auto benchmark");
        assert!(
            report.backend == "cpu"
                || report.backend.starts_with("cuda")
                || report.backend.starts_with("rocm")
                || report.backend.starts_with("vulkan")
        );
        assert!(report.verified);
    }
}
