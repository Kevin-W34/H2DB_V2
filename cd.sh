cd cmake-build-debug
rm -rf *
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)