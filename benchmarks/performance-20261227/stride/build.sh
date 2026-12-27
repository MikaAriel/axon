#!/bin/bash
set -euo pipefail
umask 077
cd -- "${0%/*}"
sha256sum -c --quiet source.sha256
cmake -S axon -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DAXON_WITH_LOCAL=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF -DAXON_WITH_CUDA=OFF -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF
nice -n 10 cmake --build build --parallel 2 --target axon_math
sha256sum build/libaxon_math.so
