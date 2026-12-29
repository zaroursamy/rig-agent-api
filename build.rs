use std::{env, path::PathBuf, process::Command};

fn main() {
    if !cfg!(feature = "llamacpp") {
        return;
    }
    println!("cargo:rerun-if-changed=native/CMakeLists.txt");
    println!("cargo:rerun-if-changed=native/llama.cpp");
    println!("cargo:rerun-if-env-changed=LLAMACPP_SOURCE_DIR");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");

    assert_eq!(
        env::var("TARGET").unwrap(),
        "aarch64-apple-darwin",
        "le moteur embarqué est configuré pour Apple Silicon (Metal)"
    );

    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let build = output.join("llama-metal");
    let deployment_target = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "11.0".into());
    let mut configure = Command::new("cmake");
    configure
        .args(["-S", "native", "-B"])
        .arg(&build)
        .args([
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_OSX_ARCHITECTURES=arm64",
        ])
        .arg(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={deployment_target}"));
    if let Some(source) = env::var_os("LLAMACPP_SOURCE_DIR") {
        configure.arg(format!(
            "-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP={}",
            PathBuf::from(source).canonicalize().unwrap().display()
        ));
    } else {
        configure.args(["-U", "FETCHCONTENT_SOURCE_DIR_LLAMA_CPP"]);
    }
    run(&mut configure);

    run(Command::new("cmake")
        .arg("--build")
        .arg(&build)
        .args(["--target", "rig_llama_native", "--parallel"])
        .arg(env::var("NUM_JOBS").unwrap()));

    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-lib=static=rig_llama_native");
    println!("cargo:rustc-link-lib=dylib=c++");
    for framework in ["Accelerate", "Foundation", "Metal", "MetalKit"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|error| {
        panic!("impossible d'exécuter {command:?}: {error}");
    });
    assert!(status.success(), "{command:?} a échoué ({status})");
}
