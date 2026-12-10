{
  lib,
  stdenv,
  src,
  cudaSupport ? false,
  cudaPackages ? null,
  cudaArch ? "sm_86",
  openblas ? null,
}:
assert cudaSupport -> cudaPackages != null;
assert (!cudaSupport) -> openblas != null;
stdenv.mkDerivation {
  pname = "siren-cohere-asr" + lib.optionalString cudaSupport "-cuda";
  version = "0-unstable-2026-12-08";

  inherit src;

  nativeBuildInputs = lib.optionals cudaSupport [ cudaPackages.cudatoolkit ];
  buildInputs = lib.optionals (!cudaSupport) [ openblas ];

  dontConfigure = true;

  buildPhase =
    if cudaSupport then
      ''
        runHook preBuild
        mkdir -p build
        for f in cohere_asr.c timing.c checkpoint.c audio.c; do
          cc -D_POSIX_C_SOURCE=200809L -O3 -fPIC -Wall -Wextra -std=c11 -c "$f" -o "build/''${f%.c}.o"
        done
        nvcc -std=c++17 -O3 -arch=${cudaArch} -Xcompiler -fPIC -c gpu.cu -o build/cuda.o
        nvcc -shared -Xcompiler -fPIC \
          build/cohere_asr.o build/timing.o build/checkpoint.o build/audio.o build/cuda.o \
          -lcublas -o libcohere_asr.so
        runHook postBuild
      ''
    else
      ''
        runHook preBuild
        mkdir -p build
        for f in cohere_asr.c timing.c checkpoint.c audio.c; do
          cc -D_POSIX_C_SOURCE=200809L -O3 -fPIC -Wall -Wextra -std=c11 -c "$f" -o "build/''${f%.c}.o"
        done
        cc -D_POSIX_C_SOURCE=200809L -O3 -fPIC -fopenmp -Wall -Wextra -std=c11 -c cpu.c -o build/cpu.o
        cc -shared -fPIC -fopenmp \
          build/cohere_asr.o build/timing.o build/checkpoint.o build/audio.o build/cpu.o \
          -lopenblas -lm -o libcohere_asr.so
        runHook postBuild
      '';

  installPhase = ''
    runHook preInstall
    install -Dm755 libcohere_asr.so "$out/lib/libcohere_asr.so"
    install -Dm644 cohere_asr.h "$out/include/cohere_asr.h"
    runHook postInstall
  '';

  meta = {
    description = "Shared library build of antirez/cohere-asr.c for Siren";
    homepage = "https://github.com/antirez/cohere-asr.c";
    platforms = lib.platforms.linux;
  };
}
