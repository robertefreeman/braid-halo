#!/usr/bin/env python3
"""Build-time helper: builds mini_comgr (LLVM-free libamd_comgr.so.3) for gfx1151.

1. Uses real libamd_comgr.so.3 once to compile ROCclr's built-in OpenCL blit source
   (extracted directly from libamdhip64.so.7) into a pre-baked gfx1151 ELF header.
2. Generates a version script + stub wrappers for any unused amd_comgr_* symbols.
3. Compiles mini_comgr.cpp -> libamd_comgr.so.3 (~100 KB vs 162 MB).
"""
import os
import subprocess
import sys

ROCM_LIB = sys.argv[1]
ROCM_INC = sys.argv[2]
MINI_CPP = sys.argv[3]
OUT_SO = sys.argv[4]

WORK = "/tmp/mini_comgr_build"
os.makedirs(WORK, exist_ok=True)

# Step 1: Extract the exact OpenCL blit source string from libamdhip64.so.7 and compile it
# via real libamd_comgr.so.3 to produce blit_gfx1151_elf.h (no GPU needed at build time!).
capture_c = os.path.join(WORK, "bake_blit.c")
with open(capture_c, "w") as f:
    f.write(r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <amd_comgr/amd_comgr.h>

static void die(const char *msg, amd_comgr_status_t st) {
    if (st != AMD_COMGR_STATUS_SUCCESS) {
        fprintf(stderr, "bake_blit failed at %s: status=%d\n", msg, (int)st);
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("open src"); return 2; }
    fseek(fp, 0, SEEK_END);
    size_t sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *src = (char*)malloc(sz + 1);
    if (fread(src, 1, sz, fp) != sz) return 2;
    src[sz] = '\0';
    fclose(fp);

    const char *isa = "amdgcn-amd-amdhsa--gfx1151";
    amd_comgr_action_info_t info;
    die("create_action_info", amd_comgr_create_action_info(&info));
    die("set_isa", amd_comgr_action_info_set_isa_name(info, isa));
    die("set_lang", amd_comgr_action_info_set_language(info, AMD_COMGR_LANGUAGE_OPENCL_1_2));
    const char *opts_compile[] = {
        "-O3", "-cl-kernel-arg-info", "-D__OPENCL_VERSION__=200", "-D__IMAGE_SUPPORT__=1",
        "-Xclang",
        "-cl-ext=+cl_khr_fp64,+cl_khr_global_int32_base_atomics,+cl_khr_global_int32_extended_atomics,"
        "+cl_khr_local_int32_base_atomics,+cl_khr_local_int32_extended_atomics,+cl_khr_int64_base_atomics,"
        "+cl_khr_int64_extended_atomics,+cl_khr_3d_image_writes,+cl_khr_byte_addressable_store,+cl_khr_fp16,"
        "+cl_khr_gl_sharing,+cl_amd_device_attribute_query,+cl_amd_media_ops,+cl_amd_media_ops2,"
        "+cl_khr_image2d_from_buffer,+cl_khr_subgroups,+cl_khr_depth_images,+cl_khr_mipmap_image,"
        "+cl_khr_mipmap_image_writes,+cl_amd_copy_buffer_p2p,+cl_amd_assembly_program",
        "-mllvm", "-amdgpu-prelink", "-mcode-object-version=5"
    };
    die("set_opts_compile", amd_comgr_action_info_set_option_list(info, opts_compile, 9));

    amd_comgr_data_t d_src;
    die("create_data", amd_comgr_create_data(AMD_COMGR_DATA_KIND_SOURCE, &d_src));
    die("set_data", amd_comgr_set_data(d_src, sz, src));
    die("set_name", amd_comgr_set_data_name(d_src, "CompileSource"));

    amd_comgr_data_set_t ds_in, ds_bc, ds_lbc, ds_reloc, ds_exec;
    die("ds_in", amd_comgr_create_data_set(&ds_in));
    die("ds_bc", amd_comgr_create_data_set(&ds_bc));
    die("ds_lbc", amd_comgr_create_data_set(&ds_lbc));
    die("ds_reloc", amd_comgr_create_data_set(&ds_reloc));
    die("ds_exec", amd_comgr_create_data_set(&ds_exec));
    die("add_src", amd_comgr_data_set_add(ds_in, d_src));

    die("action_12", amd_comgr_do_action(AMD_COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC, info, ds_in, ds_bc));
    const char *opts_linkbc[] = {"code_object_v5"};
    die("set_opts_linkbc", amd_comgr_action_info_set_option_list(info, opts_linkbc, 1));
    die("action_3",  amd_comgr_do_action(AMD_COMGR_ACTION_LINK_BC_TO_BC, info, ds_bc, ds_lbc));
    const char *opts_cg[] = {"-O3", "-cl-kernel-arg-info", "-mllvm", "-amdgpu-internalize-symbols", "-mcode-object-version=5"};
    die("set_opts_cg", amd_comgr_action_info_set_option_list(info, opts_cg, 5));
    die("action_4",  amd_comgr_do_action(AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE, info, ds_lbc, ds_reloc));
    die("set_opts_link", amd_comgr_action_info_set_option_list(info, NULL, 0));
    die("action_7",  amd_comgr_do_action(AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, info, ds_reloc, ds_exec));

    size_t cnt = 0;
    die("cnt", amd_comgr_action_data_count(ds_exec, AMD_COMGR_DATA_KIND_EXECUTABLE, &cnt));
    if (cnt == 0) { fprintf(stderr, "no executable produced\n"); return 1; }
    amd_comgr_data_t d_exec;
    die("get_exec", amd_comgr_action_data_get_data(ds_exec, AMD_COMGR_DATA_KIND_EXECUTABLE, 0, &d_exec));
    size_t esz = 0;
    die("get_sz", amd_comgr_get_data(d_exec, &esz, NULL));
    unsigned char *ebuf = (unsigned char*)malloc(esz);
    die("get_bytes", amd_comgr_get_data(d_exec, &esz, (char*)ebuf));

    FILE *out = fopen(argv[2], "wb");
    fwrite(ebuf, 1, esz, out);
    fclose(out);
    fprintf(stderr, "Baked ROCclr blit ELF for gfx1151: %zu bytes\n", esz);
    return 0;
}
''')

# Extract all ROCclr blit OpenCL source strings directly from libamdhip64.so.7:
#   1. Buffer blit kernels (fillBuffer/copyBuffer/batchMemOp)
#   2. Image blit kernels (fillImage/copyImage/copyBufferToImage/copyImageToBuffer)
#   3. StreamOps + initHeap + gwsInit (the 989B variant with gwsInit)
hip_so = os.path.join(ROCM_LIB, "libamdhip64.so.7")
data = open(hip_so, "rb").read()

def extract_cstr_containing(needle: bytes) -> bytes:
    pos = data.find(needle)
    if pos < 0:
        raise RuntimeError(f"Could not find {needle!r} in libamdhip64.so.7")
    start = data.rfind(b"\x00", max(0, pos - 16384), pos) + 1
    end = data.find(b"\x00", pos)
    return data[start:end]

parts = [
    extract_cstr_containing(b"extern void __amd_fillBufferAligned2D("),
    extract_cstr_containing(b"__kernel void __amd_rocclr_fillImage("),
    extract_cstr_containing(b"__kernel void __amd_rocclr_gwsInit("),
]
blit_src = b"\n".join(parts)

blit_src_path = os.path.join(WORK, "blit.cl")
with open(blit_src_path, "wb") as f:
    f.write(blit_src)
print(f"Extracted ROCclr blit OpenCL source: {len(blit_src)} bytes")

bake_bin = os.path.join(WORK, "bake_blit")
subprocess.check_call([
    "gcc", "-O2", f"-I{ROCM_INC}", capture_c,
    f"-L{ROCM_LIB}", f"-Wl,-rpath,{ROCM_LIB}", "-lamd_comgr",
    "-o", bake_bin,
])
blit_elf_path = os.path.join(WORK, "blit_gfx1151.elf")
subprocess.check_call([bake_bin, blit_src_path, blit_elf_path])

elf_bytes = open(blit_elf_path, "rb").read()
hdr_path = os.path.join(WORK, "blit_gfx1151_elf.h")
with open(hdr_path, "w") as f:
    f.write("#pragma once\n#include <cstdint>\n")
    f.write(f"static const uint8_t kBlitGfx1151Elf[{len(elf_bytes)}] = {{\n")
    for i in range(0, len(elf_bytes), 16):
        chunk = elf_bytes[i:i+16]
        f.write("  " + ",".join(f"0x{b:02x}" for b in chunk) + ",\n")
    f.write("};\n")

# Step 2: Generate version script and fatal stubs for all unimplemented amd_comgr_* symbols
real_so = os.path.join(ROCM_LIB, "libamd_comgr.so.3")
nm_out = subprocess.check_output(["nm", "-D", "--defined-only", real_so], text=True)
syms = []
vers = {}
for line in nm_out.splitlines():
    parts = line.split()
    if len(parts) >= 3 and parts[2].startswith("amd_comgr_") and "@@" in parts[2]:
        name, ver = parts[2].split("@@", 1)
        syms.append((name, ver))
        vers.setdefault(ver, []).append(name)

# Find which symbols mini_comgr.cpp already defines
mini_text = open(MINI_CPP).read()
defined = set()
for name, _ in syms:
    if f" {name}(" in mini_text:
        defined.add(name)

stubs_c = os.path.join(WORK, "comgr_unused_stubs.c")
with open(stubs_c, "w") as f:
    f.write("#include <stdio.h>\n#include <stdlib.h>\n")
    for name, _ in sorted(syms):
        if name not in defined:
            f.write(
                f'int {name}(void) {{ fprintf(stderr, "FATAL [mini-comgr]: unimplemented {name}\\n"); abort(); }}\n'
            )

ver_path = os.path.join(WORK, "comgr.ver")
with open(ver_path, "w") as f:
    for v, names in sorted(vers.items()):
        f.write(f"{v} {{\n  global:\n")
        for n in sorted(names):
            f.write(f"    {n};\n")
        f.write("  local: *;\n};\n")

# Step 3: Compile & link mini_comgr into libamd_comgr.so.3
stubs_o = os.path.join(WORK, "comgr_unused_stubs.o")
subprocess.check_call(["gcc", "-O2", "-fPIC", "-c", stubs_c, "-o", stubs_o])
subprocess.check_call([
    "g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-s",
    f"-I{ROCM_INC}", f"-I{WORK}",
    MINI_CPP, stubs_o,
    f"-Wl,--version-script={ver_path}",
    "-Wl,-soname,libamd_comgr.so.3",
    "-ldl",
    "-o", OUT_SO,
])
print(f"Built {OUT_SO}: {os.path.getsize(OUT_SO)} bytes ({len(defined)} implemented, {len(syms)-len(defined)} stubbed)")
