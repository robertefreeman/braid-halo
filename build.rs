use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernels_dir = env::var_os("HALO_KERNELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("kernels"));
    let rocm_lib = env::var("HALO_ROCM_LIB").unwrap_or_else(|_| {
        "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib".to_owned()
    });

    let sam_dir = kernels_dir.join("sam31");
    let music_dir = kernels_dir.join("music");
    let breeze_dir = kernels_dir.join("breeze2");
    let sfx_dir = kernels_dir.join("sfx");
    let ditto_dir = kernels_dir.join("ditto");
    let dory2_dir = kernels_dir.join("dory2");

    println!("cargo:rerun-if-changed={}", sam_dir.join("libhalo_sam.a").display());
    println!("cargo:rerun-if-changed={}", music_dir.join("libhalo_music.a").display());
    println!("cargo:rerun-if-changed={}", breeze_dir.join("libhalo_breeze.a").display());
    println!("cargo:rerun-if-changed={}", sfx_dir.join("libhalo_sfx.a").display());
    println!("cargo:rerun-if-changed={}", ditto_dir.join("libhalo_ditto.a").display());
    println!("cargo:rerun-if-changed={}", dory2_dir.join("libhalo_dory2.a").display());
    println!("cargo:rerun-if-env-changed=HALO_KERNELS_DIR");
    println!("cargo:rerun-if-env-changed=HALO_ROCM_LIB");

    println!("cargo:rustc-link-search=native={}", sam_dir.display());
    println!("cargo:rustc-link-search=native={}", music_dir.display());
    println!("cargo:rustc-link-search=native={}", breeze_dir.display());
    println!("cargo:rustc-link-search=native={}", sfx_dir.display());
    println!("cargo:rustc-link-search=native={}", ditto_dir.display());
    println!("cargo:rustc-link-search=native={}", dory2_dir.display());
    println!("cargo:rustc-link-search=native={rocm_lib}");

    println!("cargo:rustc-link-lib=static=halo_sam");
    println!("cargo:rustc-link-lib=static=halo_music");
    println!("cargo:rustc-link-lib=static=halo_breeze");
    println!("cargo:rustc-link-lib=static=halo_sfx");
    println!("cargo:rustc-link-lib=static=halo_ditto");
    println!("cargo:rustc-link-lib=static=halo_dory2");

    println!("cargo:rustc-link-lib=dylib=hipblaslt");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=z");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
