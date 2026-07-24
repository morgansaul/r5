CC := g++
# Auto-detect CUDA install instead of hardcoding a version, so this builds on
# whatever CUDA version the target GPU machine happens to have.
# Override on the command line if needed: make CUDA_PATH=/usr/local/cuda-12.4
CUDA_PATH ?= $(shell dirname $$(dirname $$(command -v nvcc 2>/dev/null)) 2>/dev/null)
CUDA_PATH := $(if $(CUDA_PATH),$(CUDA_PATH),/usr/local/cuda)
NVCC := $(CUDA_PATH)/bin/nvcc

CCFLAGS := -O3 -std=c++11 -I$(CUDA_PATH)/include
NVCCFLAGS := -O3 -gencode=arch=compute_89,code=compute_89 -gencode=arch=compute_86,code=compute_86 -gencode=arch=compute_75,code=compute_75 -gencode=arch=compute_61,code=compute_61
LDFLAGS := -L$(CUDA_PATH)/lib64 -lcudart -pthread

CPU_SRC := RCKangaroo.cpp GpuKang.cpp Ec.cpp utils.cpp
GPU_SRC := RCGpuCore.cu

CPP_OBJECTS := $(CPU_SRC:.cpp=.o)
CU_OBJECTS := $(GPU_SRC:.cu=.o)

TARGET := rckangaroo

all: $(TARGET)

$(TARGET): $(CPP_OBJECTS) $(CU_OBJECTS)
	$(CC) $(CCFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CCFLAGS) -c $< -o $@

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

clean:
	rm -f $(CPP_OBJECTS) $(CU_OBJECTS)
