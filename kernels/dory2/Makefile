ROCM_PATH ?= /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel
HIPCC ?= hipcc
AR ?= ar
ARCH ?= gfx1151
HIPFLAGS ?= --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Wno-unused-value -Werror -I$(ROCM_PATH)/include
LDFLAGS ?= -L$(ROCM_PATH)/lib -lhipblaslt -lamdhip64 -lz

.PHONY: all clean
all: libhalo_dory2.a test_dory2

dory2_ops.o: dory2_ops.hip safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

dory2_engine.o: dory2_engine.hip halo_dory2.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

libhalo_dory2.a: dory2_ops.o dory2_engine.o
	$(AR) rcs $@ $^

test_dory2.o: test_dory2.hip halo_dory2.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_dory2: test_dory2.o libhalo_dory2.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o *.a test_dory2
