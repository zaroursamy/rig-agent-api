use anyhow::{Context, anyhow};
use rig::http_client::{Bytes, StatusCode};
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::{NonNull, null_mut};
unsafe extern "C" {
    fn rig_llama_load(
        path: *const c_char,
        context_size: i32,
        gpu_layers: i32,
        error: *mut *mut c_void,
    ) -> *mut c_void;
    fn rig_llama_free(model: *mut c_void);
    fn rig_llama_complete(model: *mut c_void, body: *const u8, length: usize) -> *mut c_void;
    fn rig_llama_result_status(response: *const c_void) -> c_int;
    fn rig_llama_result_data(response: *const c_void, length: *mut usize) -> *const u8;
    fn rig_llama_result_free(response: *mut c_void);
}

pub(super) struct Engine(NonNull<c_void>);

// The engine owns its native worker. Rust moves ownership but serializes calls
// to the native chat handler through the mutex in LocalInference.
unsafe impl Send for Engine {}

impl Engine {
    pub(super) fn load(path: &Path, context_size: i32, gpu_layers: i32) -> anyhow::Result<Self> {
        anyhow::ensure!(
            path.is_file(),
            "fichier GGUF introuvable : {}",
            path.display()
        );
        let path = CString::new(path.as_os_str().as_encoded_bytes())?;
        let mut error = null_mut();
        let model = unsafe { rig_llama_load(path.as_ptr(), context_size, gpu_layers, &mut error) };
        if let Some(model) = NonNull::new(model) {
            return Ok(Self(model));
        }

        let error = NativeResult::new(error)?;
        Err(anyhow!("{}", String::from_utf8_lossy(error.bytes())))
    }

    pub(super) fn complete(&mut self, body: &[u8]) -> anyhow::Result<(StatusCode, Bytes)> {
        let response = unsafe { rig_llama_complete(self.0.as_ptr(), body.as_ptr(), body.len()) };
        let response = NativeResult::new(response)?;
        let status = unsafe { rig_llama_result_status(response.0.as_ptr()) };
        Ok((
            StatusCode::from_u16(u16::try_from(status)?)?,
            Bytes::copy_from_slice(response.bytes()),
        ))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { rig_llama_free(self.0.as_ptr()) };
    }
}

struct NativeResult(NonNull<c_void>);

impl NativeResult {
    fn new(result: *mut c_void) -> anyhow::Result<Self> {
        NonNull::new(result)
            .map(Self)
            .context("résultat llama.cpp absent")
    }

    fn bytes(&self) -> &[u8] {
        let mut length = 0;
        let data = unsafe { rig_llama_result_data(self.0.as_ptr(), &mut length) };
        // The native string is owned by this result and is never mutated.
        unsafe { std::slice::from_raw_parts(data, length) }
    }
}

impl Drop for NativeResult {
    fn drop(&mut self) {
        unsafe { rig_llama_result_free(self.0.as_ptr()) };
    }
}
