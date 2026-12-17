# Patched TensorFold 1.4.2 server for Qwen3.8-Flash-Next on DGX Spark.
# Build context: the zig --prefix output directory (holds native/bin/tensorfold-native).

# Signed 1.4.2 release archive: grammar runtime and notices.
FROM ubuntu:24.04 AS fetch
ARG TENSORFOLD_VERSION=1.4.2
ARG TENSORFOLD_COMMIT=4781e2836f6fe6b01ac423480585fc4cad151317
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl openssl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /fetch
RUN set -eu; \
    curl -fsSL -o trust.json "https://raw.githubusercontent.com/ashhart/TensorFold/$TENSORFOLD_COMMIT/packaging/runtime-trust.json"; \
    sed -n 's/.*"ed25519PublicKey": *"\([^"]*\)".*/\1/p' trust.json | sed 's/\\n/\n/g' > release.pem; \
    a="tensorfold-$TENSORFOLD_VERSION-linux-aarch64.tar.gz"; \
    u="https://github.com/ashhart/TensorFold/releases/download/v$TENSORFOLD_VERSION"; \
    curl -fsSLO "$u/$a" -fsSLO "$u/$a.sha256" -fsSLO "$u/$a.sha256.sig"; \
    sha256sum -c "$a.sha256"; \
    { printf 'tensorfold-native-checksum-v1\n'; cat "$a.sha256"; } > signed; \
    openssl pkeyutl -verify -pubin -inkey release.pem -rawin -in signed -sigfile "$a.sha256.sig"; \
    mkdir /opt/tensorfold; \
    tar -xzf "$a" -C /opt/tensorfold --strip-components=1; \
    cd /opt/tensorfold && sha256sum --quiet -c SHA256SUMS

# The exact JPEG/WebP decoder releases the server accepts for image input.
FROM ubuntu:24.04 AS codecs
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git cmake nasm build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN set -eu; \
    git clone --depth 1 --branch 3.1.4.1 https://github.com/libjpeg-turbo/libjpeg-turbo /src/jpeg; \
    test "$(git -C /src/jpeg rev-parse HEAD)" = 9217719d3a58633923b096af4c1d50d304768a64; \
    cmake -S /src/jpeg -B /build/jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_STATIC=OFF -DCMAKE_INSTALL_PREFIX=/codecs; \
    cmake --build /build/jpeg -j4 --target install; \
    git clone --depth 1 --branch v1.6.0 https://github.com/webmproject/libwebp /src/webp; \
    test "$(git -C /src/webp rev-parse HEAD)" = 4fa21912338357f89e4fd51cf2368325b59e9bd9; \
    cmake -S /src/webp -B /build/webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
      -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
      -DWEBP_BUILD_EXTRAS=OFF -DCMAKE_INSTALL_PREFIX=/codecs; \
    cmake --build /build/webp -j4 --target install; \
    mkdir -p /out/lib /out/LICENSES/libjpeg-turbo /out/LICENSES/libwebp; \
    cp -a /codecs/lib*/libturbojpeg.so* /codecs/lib*/libwebpdecoder.so* /out/lib/; \
    cp /src/jpeg/LICENSE.md /out/LICENSES/libjpeg-turbo/; \
    cp /src/webp/COPYING /src/webp/PATENTS /out/LICENSES/libwebp/

# CUDA 13 runtime for cuBLASLt (vision tower, projections).
FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04
COPY --from=fetch /opt/tensorfold /opt/tensorfold
COPY --from=codecs /out/ /opt/tensorfold/
COPY native/bin/tensorfold-native /opt/tensorfold/bin/tensorfold-native
ENV PATH=/opt/tensorfold/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TENSORFOLD_NO_UPDATE_CHECK=1 \
    HF_HUB_OFFLINE=1
ENTRYPOINT ["tensorfold-native"]
CMD ["--version"]
