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

RUN RUSTFLAGS="-C target-cpu=znver5" cargo build --release

FROM rocm102-min:gfx1151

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
