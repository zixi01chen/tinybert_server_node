DIR=$(cd "$(dirname "$0")"; pwd)

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++

rm -rf build_arm
mkdir build_arm
cd build_arm

cmake ${DIR}

make -j$(nproc)

cd ..