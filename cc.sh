cd cmake-build-release
rm -rf *
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)