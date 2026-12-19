#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case)]
pub mod hip_runtime;
#[cfg(feature = "hiprand")]
pub mod hiprand;
pub mod rocblas;
