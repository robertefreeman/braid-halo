ROCM_PATH ?= /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel
HIPCC ?= hipcc
AR ?= ar
ARCH ?= gfx1151
HIPFLAGS ?= --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Wno-unused-value -Werror -I$(ROCM_PATH)/include
LDFLAGS ?= -L$(ROCM_PATH)/lib -lhipblaslt -lamdhip64 -lz

.PHONY: all clean
all: libhalo_sfx.a test_sfx_dit test_sfx_te test_sfx_dec

sfx_dit.o: sfx_dit.hip halo_sfx.h safetensors_io.h sfx_common.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

sfx_te.o: sfx_te.hip halo_sfx.h safetensors_io.h sfx_common.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

sfx_dec.o: sfx_dec.hip halo_sfx.h safetensors_io.h sfx_common.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

libhalo_sfx.a: sfx_dit.o sfx_te.o sfx_dec.o
	$(AR) rcs $@ $^

test_sfx_dit.o: test_sfx_dit.hip halo_sfx.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_sfx_dit: test_sfx_dit.o libhalo_sfx.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_sfx_te.o: test_sfx_te.hip halo_sfx.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_sfx_te: test_sfx_te.o libhalo_sfx.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_sfx_dec.o: test_sfx_dec.hip halo_sfx.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_sfx_dec: test_sfx_dec.o libhalo_sfx.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o *.a test_sfx_dit test_sfx_te test_sfx_dec
