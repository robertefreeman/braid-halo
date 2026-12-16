FROM rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_PATH=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel \
    PATH=/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates pkg-config && \
    rm -rf /var/lib/apt/lists/* && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal

WORKDIR /build
COPY kernels/ kernels/
RUN make -C kernels clean && make -C kernels -j4 all

COPY Cargo.toml build.rs ./
COPY src/ src/
COPY web/ web/
COPY docker/ docker/

ENV HALO_KERNELS_DIR=/build/kernels \
    HALO_ROCM_LIB=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib

ARG BRAID_FEATURES=""
RUN RUSTFLAGS="-C target-cpu=znver5" cargo build --release --features "$BRAID_FEATURES" && \
    strip /build/target/release/braid-halo

# Assemble minimal FROM scratch rootfs:
#   - gfx1151 ROCm 10.2 runtime (no rocblas/rocsolver/hipblas, stubbed librocroller.so.1,
#     and LLVM-free mini-comgr with pre-baked gfx1151 ROCclr blit ELF: 121 KB vs 162 MB)
#   - 7 glibc/libstdc++ shared libs + dynamic loader + NSS DNS + CA certs (~6 MB vs 91 MB Ubuntu)
#   - /tmp and /data directories
RUN set -e; \
    R=/rootfs; \
    mkdir -p "$R/opt/rocm-min/lib/hipblaslt/library" \
             "$R/lib/x86_64-linux-gnu" \
             "$R/lib64" \
             "$R/etc/ssl/certs" \
             "$R/usr/local/bin" \
             "$R/tmp" "$R/data"; \
    chmod 1777 "$R/tmp"; \
    D=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib; \
    I=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/include; \
    C=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib; \
    for f in libhipblaslt.so.1 libamdhip64.so.7 libtensilelite-host.so.1 \
             libroctx64.so.4 liborigami.so.1 librocm_kpack.so.0 \
             librocprofiler-register.so.0 libhsa-runtime64.so.1; do \
        cp -L "$D/$f" "$R/opt/rocm-min/lib/"; \
    done; \
    cp -L "$C/llvm/lib/libomp.so" "$R/opt/rocm-min/lib/"; \
    for f in librocm_sysdeps_z.so.1 librocm_sysdeps_zstd.so.1 librocm_sysdeps_elf.so.1 \
             librocm_sysdeps_drm.so.2 librocm_sysdeps_drm_amdgpu.so.1 librocm_sysdeps_numa.so.1 \
             librocm_sysdeps_liblzma.so.5 librocm_sysdeps_bz2.so; do \
        cp -L "$C/rocm_sysdeps/lib/$f" "$R/opt/rocm-min/lib/"; \
    done; \
    cp -rL "$D/hipblaslt/library/gfx1151" "$R/opt/rocm-min/lib/hipblaslt/library/gfx1151"; \
    python3 -c 'import subprocess; out=subprocess.check_output(["nm","-D","-u","/rootfs/opt/rocm-min/lib/libhipblaslt.so.1"],text=True); syms=sorted({l.split()[1].split("@")[0] for l in out.splitlines() if len(l.split())>=2 and l.split()[0]=="U" and "rocRoller" in l.split()[1]}); open("/tmp/rocroller_stub.c","w").write("#include <stdio.h>\n#include <stdlib.h>\n" + "".join(f"void {s}(void){{fprintf(stderr,\"FATAL: rocRoller stub called: {s}\\n\");abort();}}\n" for s in syms))'; \
    gcc -shared -fPIC -O2 -s -Wl,-soname,librocroller.so.1 /tmp/rocroller_stub.c -o "$R/opt/rocm-min/lib/librocroller.so.1"; \
    rm -f /tmp/rocroller_stub.c; \
    python3 /build/docker/build_mini_comgr.py "$D" "$I" /build/docker/mini_comgr.cpp "$R/opt/rocm-min/lib/libamd_comgr.so.3"; \
    for f in libc.so.6 libm.so.6 libdl.so.2 librt.so.1 libpthread.so.0 \
             libgcc_s.so.1 libstdc++.so.6 libresolv.so.2 libnss_dns.so.2 libnss_files.so.2; do \
        [ -e "/lib/x86_64-linux-gnu/$f" ] && cp -L "/lib/x86_64-linux-gnu/$f" "$R/lib/x86_64-linux-gnu/" || true; \
    done; \
    cp -L /lib64/ld-linux-x86-64.so.2 "$R/lib64/"; \
    cp -L /etc/ssl/certs/ca-certificates.crt "$R/etc/ssl/certs/"; \
    printf 'root:x:0:0:root:/root:/sbin/nologin\n' > "$R/etc/passwd"; \
    printf 'root:x:0:\nvideo:x:44:\nrender:x:992:\n' > "$R/etc/group"; \
    printf 'hosts: files dns\n' > "$R/etc/nsswitch.conf"; \
    cp /build/target/release/braid-halo "$R/usr/local/bin/braid-halo"

FROM scratch

COPY --from=builder /rootfs /

ENV LD_LIBRARY_PATH=/opt/rocm-min/lib:/lib/x86_64-linux-gnu \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    HSA_USE_SVM=0 \
    ROCBLAS_USE_HIPBLASLT=1 \
    BRAID_DATA_DIR=/data \
    BRAID_PORT=8000 \
    RUST_LOG=braid_halo=info

EXPOSE 8000
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/usr/local/bin/braid-halo", "--healthcheck"]

ENTRYPOINT ["/usr/local/bin/braid-halo"]
