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

ENV HALO_KERNELS_DIR=/build/kernels \
    HALO_ROCM_LIB=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib

RUN RUSTFLAGS="-C target-cpu=znver5" cargo build --release && \
    strip /build/target/release/braid-halo

# Assemble minimal gfx1151 ROCm 10.2 runtime (no rocblas/rocsolver/hipblas, and stubbed librocroller.so.1
# since gfx1151 FP16/BF16 GEMMs use the precompiled TensileLite library in hipblaslt/library/gfx1151/).
RUN set -e; \
    mkdir -p /opt/rocm-min/lib/hipblaslt/library; \
    D=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib; \
    C=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib; \
    for f in libhipblaslt.so.1 libamdhip64.so.7 libtensilelite-host.so.1 \
             libroctx64.so.4 liborigami.so.1 librocm_kpack.so.0 \
             librocprofiler-register.so.0 libhsa-runtime64.so.1 libamd_comgr.so.3; do \
        cp -L "$D/$f" /opt/rocm-min/lib/; \
    done; \
    cp -L "$C/llvm/lib/libomp.so" /opt/rocm-min/lib/; \
    for f in librocm_sysdeps_z.so.1 librocm_sysdeps_zstd.so.1 librocm_sysdeps_elf.so.1 \
             librocm_sysdeps_drm.so.2 librocm_sysdeps_drm_amdgpu.so.1 librocm_sysdeps_numa.so.1 \
             librocm_sysdeps_liblzma.so.5 librocm_sysdeps_bz2.so; do \
        cp -L "$C/rocm_sysdeps/lib/$f" /opt/rocm-min/lib/; \
    done; \
    cp -rL "$D/hipblaslt/library/gfx1151" /opt/rocm-min/lib/hipblaslt/library/gfx1151; \
    python3 -c 'import subprocess; out=subprocess.check_output(["nm","-D","-u","/opt/rocm-min/lib/libhipblaslt.so.1"],text=True); syms=sorted({l.split()[1].split("@")[0] for l in out.splitlines() if len(l.split())>=2 and l.split()[0]=="U" and "rocRoller" in l.split()[1]}); open("/tmp/rocroller_stub.c","w").write("#include <stdio.h>\n#include <stdlib.h>\n" + "".join(f"void {s}(void){{fprintf(stderr,\"FATAL: rocRoller stub called: {s}\\n\");abort();}}\n" for s in syms))'; \
    gcc -shared -fPIC -O2 -s -Wl,-soname,librocroller.so.1 /tmp/rocroller_stub.c -o /opt/rocm-min/lib/librocroller.so.1; \
    rm -f /tmp/rocroller_stub.c

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates libstdc++6 && \
    rm -rf /var/lib/apt/lists/* /usr/share/doc/* /usr/share/man/*

COPY --from=builder /opt/rocm-min/lib /opt/rocm-min/lib
COPY --from=builder /build/target/release/braid-halo /usr/local/bin/braid-halo

ENV LD_LIBRARY_PATH=/opt/rocm-min/lib \
    HSA_USE_SVM=0 \
    ROCBLAS_USE_HIPBLASLT=1 \
    BRAID_DATA_DIR=/data \
    BRAID_PORT=8000 \
    RUST_LOG=braid_halo=info

EXPOSE 8000
VOLUME ["/data"]

ENTRYPOINT ["/usr/local/bin/braid-halo"]
