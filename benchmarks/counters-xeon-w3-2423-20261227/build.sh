set -euo pipefail
(cd source && sha256sum --quiet -c ../source.sha256)
CMAKE=$(command -v cmake || find "$HOME" -maxdepth 4 -type f -name cmake -path '*/cmake*/bin/cmake' |head -1)
: "${CMAKE:?missing cmake}"
PY=${PY:-$(command -v python3)}
echo "using compiler $(g++ --version |head -1)"
"$CMAKE" -S source -B build -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF -DAXON_WITH_CUDA=OFF -DAXON_WITH_TBB=OFF -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF -DAXON_WITH_PYTHON=ON -DAXON_CPU_TARGET=PORTABLE -DPython3_EXECUTABLE="$PY" -DBUILD_TESTING=ON "$@"
"$CMAKE" --build build --parallel 4 --target axon_python axon_counters axon_matmul_test
g++ -O3 -DNDEBUG -std=c++23 -fPIC -march=x86-64 -mtune=generic -fno-fast-math -ffp-contract=off -Iprior/include -shared prior/src/{math,matmul,fft}.cpp -o build/prior.so
g++ -O3 -DNDEBUG -std=c++23 -fPIC -Isource/include -shared source/src/counters.cpp pmu.cpp -o build/pmu.so
sha256sum build/*.so
