use std::env;

use candle_accel_ffi::{backend_info, benchmark};
use serde_json::json;

fn usage() {
    eprintln!(
        "usage:\n  candle-accel-probe info\n  candle-accel-probe bench --backend auto|cpu|cuda|rocm|vulkan \\\n      [--m 1024] [--k 1024] [--n 1024] [--iters 20] [--warmup 3] [--no-verify]"
    );
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("info");
    if flag(&args, "--help") || flag(&args, "-h") {
        usage();
        return;
    }
    match command {
        "info" => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({"ok": true, "result": backend_info()}))
                    .unwrap()
            );
        }
        "bench" => {
            let backend = value(&args, "--backend").unwrap_or_else(|| "auto".to_string());
            let m = value(&args, "--m")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1024);
            let k = value(&args, "--k")
                .and_then(|v| v.parse().ok())
                .unwrap_or(m);
            let n = value(&args, "--n")
                .and_then(|v| v.parse().ok())
                .unwrap_or(m);
            let iters = value(&args, "--iters")
                .and_then(|v| v.parse().ok())
                .unwrap_or(20);
            let warmup = value(&args, "--warmup")
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            let verify = !flag(&args, "--no-verify");
            match benchmark(&backend, m, k, n, iters, warmup, verify) {
                Ok(report) => println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({"ok": true, "result": report})).unwrap()
                ),
                Err(error) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({"ok": false, "error": error}))
                            .unwrap()
                    );
                    std::process::exit(1);
                }
            }
        }
        _ => {
            usage();
            std::process::exit(2);
        }
    }
}
