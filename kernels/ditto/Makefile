ROCM_PATH ?= /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel
HIPCC ?= hipcc
AR ?= ar
ARCH ?= gfx1151
HIPFLAGS ?= --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Wno-unused-value -Werror -I$(ROCM_PATH)/include
LDFLAGS ?= -L$(ROCM_PATH)/lib -lhipblaslt -lamdhip64 -lz

.PHONY: all clean
all: libhalo_ditto.a test_ditto_render test_ditto_lmdm test_ditto_hubert

ditto_liveportrait.o: ditto_liveportrait.hip halo_ditto.h ditto_common.h ditto_lp_kernels.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

ditto_lmdm.o: ditto_lmdm.hip halo_ditto.h ditto_common.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

ditto_hubert.o: ditto_hubert.hip halo_ditto.h ditto_common.h safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

libhalo_ditto.a: ditto_liveportrait.o ditto_lmdm.o ditto_hubert.o
	$(AR) rcs $@ $^

test_ditto_render.o: test_ditto_render.hip halo_ditto.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_ditto_render: test_ditto_render.o libhalo_ditto.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_ditto_lmdm.o: test_ditto_lmdm.hip halo_ditto.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_ditto_lmdm: test_ditto_lmdm.o libhalo_ditto.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_ditto_hubert.o: test_ditto_hubert.hip halo_ditto.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_ditto_hubert: test_ditto_hubert.o libhalo_ditto.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o *.a test_ditto_render test_ditto_lmdm test_ditto_hubert
