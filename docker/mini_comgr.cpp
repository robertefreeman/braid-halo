// mini_comgr.cpp — Minimal LLVM-free drop-in replacement for libamd_comgr.so.3
// targeting precompiled AMD Strix Halo (gfx1151, ROCm 10.2) HIP binaries.
//
// Implements only the runtime paths actually exercised by libamdhip64.so.7:
//   1. Pre-baked ROCclr blit ELF (captured at Docker build time via real comgr)
//      served directly on actions 12 -> 3 -> 4 -> 7.
//   2. __CLANG_OFFLOAD_BUNDLE__ (raw + zstd-compressed CCB) unbundling & lookup.
//   3. 64-bit ELF .note (NT_AMDGPU_METADATA MsgPack) & .symtab/.dynsym reader.
//   4. Static gfx1151 ISA metadata table.
//
// Any unsupported JIT/disassembly/symbolizer API logs a clear fatal message and aborts.

#include <amd_comgr/amd_comgr.h>
#include <elf.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "blit_gfx1151_elf.h"

namespace {

// ---------------------------------------------------------------------------
// Metadata tree (all scalars formatted as strings per Comgr API spec)
// ---------------------------------------------------------------------------
struct MetaNode {
    amd_comgr_metadata_kind_t kind = AMD_COMGR_METADATA_KIND_NULL;
    std::string str;
    std::vector<std::pair<std::string, std::shared_ptr<MetaNode>>> map;
    std::vector<std::shared_ptr<MetaNode>> list;

    static std::shared_ptr<MetaNode> make_str(std::string s) {
        auto n = std::make_shared<MetaNode>();
        n->kind = AMD_COMGR_METADATA_KIND_STRING;
        n->str = std::move(s);
        return n;
    }
    static std::shared_ptr<MetaNode> make_map() {
        auto n = std::make_shared<MetaNode>();
        n->kind = AMD_COMGR_METADATA_KIND_MAP;
        return n;
    }
    static std::shared_ptr<MetaNode> make_list() {
        auto n = std::make_shared<MetaNode>();
        n->kind = AMD_COMGR_METADATA_KIND_LIST;
        return n;
    }
};

struct MetaHandle {
    std::shared_ptr<MetaNode> node;
};

static amd_comgr_metadata_node_t wrap_meta(std::shared_ptr<MetaNode> n) {
    auto *h = new MetaHandle{std::move(n)};
    return amd_comgr_metadata_node_t{reinterpret_cast<uint64_t>(h)};
}

static MetaNode *unwrap_meta(amd_comgr_metadata_node_t m) {
    if (!m.handle) return nullptr;
    return reinterpret_cast<MetaHandle *>(m.handle)->node.get();
}

// ---------------------------------------------------------------------------
// Minimal MsgPack decoder (AMDGPU COv3+ .note metadata)
// ---------------------------------------------------------------------------
struct MsgPackReader {
    const uint8_t *p;
    size_t n;
    size_t pos = 0;

    bool need(size_t k) const { return pos + k <= n; }
    uint8_t u8() { return p[pos++]; }
    uint16_t be16() {
        uint16_t v = (uint16_t(p[pos]) << 8) | p[pos + 1];
        pos += 2;
        return v;
    }
    uint32_t be32() {
        uint32_t v = (uint32_t(p[pos]) << 24) | (uint32_t(p[pos + 1]) << 16) |
                     (uint32_t(p[pos + 2]) << 8) | p[pos + 3];
        pos += 4;
        return v;
    }
    uint64_t be64() {
        uint64_t hi = be32(), lo = be32();
        return (hi << 32) | lo;
    }

    std::shared_ptr<MetaNode> read() {
        if (!need(1)) return nullptr;
        uint8_t b = u8();
        if (b <= 0x7f) return MetaNode::make_str(std::to_string(unsigned(b)));
        if (b >= 0xe0) return MetaNode::make_str(std::to_string(int(int8_t(b))));
        if ((b & 0xf0) == 0x80) return read_map(b & 0x0f);
        if ((b & 0xf0) == 0x90) return read_array(b & 0x0f);
        if ((b & 0xe0) == 0xa0) return read_str(b & 0x1f);

        switch (b) {
            case 0xc0: return std::make_shared<MetaNode>();
            case 0xc2: return MetaNode::make_str("0");
            case 0xc3: return MetaNode::make_str("1");
            case 0xc4: if (!need(1)) return nullptr; return read_str(u8());
            case 0xc5: if (!need(2)) return nullptr; return read_str(be16());
            case 0xc6: if (!need(4)) return nullptr; return read_str(be32());
            case 0xca: {
                if (!need(4)) return nullptr;
                uint32_t bits = be32();
                float fv;
                std::memcpy(&fv, &bits, 4);
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%g", double(fv));
                return MetaNode::make_str(buf);
            }
            case 0xcb: {
                if (!need(8)) return nullptr;
                uint64_t bits = be64();
                double dv;
                std::memcpy(&dv, &bits, 8);
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%g", dv);
                return MetaNode::make_str(buf);
            }
            case 0xcc: if (!need(1)) return nullptr; return MetaNode::make_str(std::to_string(unsigned(u8())));
            case 0xcd: if (!need(2)) return nullptr; return MetaNode::make_str(std::to_string(unsigned(be16())));
            case 0xce: if (!need(4)) return nullptr; return MetaNode::make_str(std::to_string(be32()));
            case 0xcf: if (!need(8)) return nullptr; return MetaNode::make_str(std::to_string(be64()));
            case 0xd0: if (!need(1)) return nullptr; return MetaNode::make_str(std::to_string(int(int8_t(u8()))));
            case 0xd1: if (!need(2)) return nullptr; return MetaNode::make_str(std::to_string(int(int16_t(be16()))));
            case 0xd2: if (!need(4)) return nullptr; return MetaNode::make_str(std::to_string(int32_t(be32())));
            case 0xd3: if (!need(8)) return nullptr; return MetaNode::make_str(std::to_string(int64_t(be64())));
            case 0xd9: if (!need(1)) return nullptr; return read_str(u8());
            case 0xda: if (!need(2)) return nullptr; return read_str(be16());
            case 0xdb: if (!need(4)) return nullptr; return read_str(be32());
            case 0xdc: if (!need(2)) return nullptr; return read_array(be16());
            case 0xdd: if (!need(4)) return nullptr; return read_array(be32());
            case 0xde: if (!need(2)) return nullptr; return read_map(be16());
            case 0xdf: if (!need(4)) return nullptr; return read_map(be32());
            default:
                std::fprintf(stderr, "[mini-comgr] unknown msgpack tag 0x%02x\n", b);
                return nullptr;
        }
    }

    std::shared_ptr<MetaNode> read_str(size_t len) {
        if (!need(len)) return nullptr;
        std::string s(reinterpret_cast<const char *>(p + pos), len);
        pos += len;
        return MetaNode::make_str(std::move(s));
    }
    std::shared_ptr<MetaNode> read_array(size_t len) {
        auto arr = MetaNode::make_list();
        arr->list.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            auto el = read();
            if (!el) return nullptr;
            arr->list.push_back(std::move(el));
        }
        return arr;
    }
    std::shared_ptr<MetaNode> read_map(size_t len) {
        auto mp = MetaNode::make_map();
        mp->map.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            auto k = read();
            auto v = read();
            if (!k || !v) return nullptr;
            mp->map.emplace_back(k->str, std::move(v));
        }
        return mp;
    }
};

// ---------------------------------------------------------------------------
// Data objects, DataSets, ActionInfo, Symbols
// ---------------------------------------------------------------------------
struct DataObj {
    std::atomic<int> refcnt{1};
    amd_comgr_data_kind_t kind = AMD_COMGR_DATA_KIND_UNDEF;
    std::string name;
    std::vector<uint8_t> bytes;
};

struct DataSetObj {
    std::vector<DataObj *> items;
    ~DataSetObj() {
        for (auto *d : items) {
            if (d->refcnt.fetch_sub(1) == 1) delete d;
        }
    }
};

struct ActionInfoObj {
    std::string isa_name;
    amd_comgr_language_t language = AMD_COMGR_LANGUAGE_NONE;
    std::vector<std::string> options;
    std::vector<std::string> bundle_entry_ids;
    std::string workdir;
    bool logging = false;
};

struct SymbolObj {
    std::string name;
    amd_comgr_symbol_type_t type = AMD_COMGR_SYMBOL_TYPE_NOTYPE;
    uint64_t size = 0;
    uint64_t value = 0;
    bool is_undefined = false;
};

static DataObj *as_data(amd_comgr_data_t d) { return reinterpret_cast<DataObj *>(d.handle); }
static DataSetObj *as_ds(amd_comgr_data_set_t d) { return reinterpret_cast<DataSetObj *>(d.handle); }
static ActionInfoObj *as_ai(amd_comgr_action_info_t a) { return reinterpret_cast<ActionInfoObj *>(a.handle); }
static SymbolObj *as_sym(amd_comgr_symbol_t s) { return reinterpret_cast<SymbolObj *>(s.handle); }

// ---------------------------------------------------------------------------
// ELF helpers (64-bit little-endian AMDGPU ELF)
// ---------------------------------------------------------------------------
static bool is_elf64(const std::vector<uint8_t> &b) {
    return b.size() >= sizeof(Elf64_Ehdr) &&
           b[0] == 0x7f && b[1] == 'E' && b[2] == 'L' && b[3] == 'F' &&
           b[4] == ELFCLASS64;
}

static std::string elf_isa_name(const std::vector<uint8_t> &b) {
    if (!is_elf64(b)) return "";
    Elf64_Ehdr eh;
    std::memcpy(&eh, b.data(), sizeof(eh));
    if (eh.e_machine != 224) return ""; // EM_AMDGPU = 224
    uint32_t mach = eh.e_flags & 0xffu;
    const char *proc = "gfx1151";
    // EF_AMDGPU_MACH_AMDGCN_GFX1151 = 0x4a; fallback to gfx1151 for our build
    if (mach == 0x4a) proc = "gfx1151";
    else if (mach == 0x41) proc = "gfx1100";
    else if (mach == 0x42) proc = "gfx1101";
    else if (mach == 0x43) proc = "gfx1102";
    else if (mach == 0x44) proc = "gfx1103";
    else if (mach == 0x49) proc = "gfx1150";
    else if (mach == 0x55) proc = "gfx1152";
    else if (mach == 0x58) proc = "gfx1153";
    else if (mach == 0x5e) proc = "gfx11-generic";
    std::string isa = std::string("amdgcn-amd-amdhsa--") + proc;
    // Feature bits (XNACK / SRAM_ECC) for COv4+: bits 8..11
    uint32_t xnack = (eh.e_flags >> 8) & 0x3u;
    uint32_t sramecc = (eh.e_flags >> 10) & 0x3u;
    if (sramecc == 2) isa += ":sramecc-";
    else if (sramecc == 3) isa += ":sramecc+";
    if (xnack == 2) isa += ":xnack-";
    else if (xnack == 3) isa += ":xnack+";
    return isa;
}

static std::shared_ptr<MetaNode> parse_elf_metadata(const std::vector<uint8_t> &b) {
    if (!is_elf64(b)) return nullptr;
    Elf64_Ehdr eh;
    std::memcpy(&eh, b.data(), sizeof(eh));

    auto merge_meta = [](std::shared_ptr<MetaNode> &dst, std::shared_ptr<MetaNode> src) {
        if (!src) return;
        if (!dst) { dst = std::move(src); return; }
        if (dst->kind != AMD_COMGR_METADATA_KIND_MAP || src->kind != AMD_COMGR_METADATA_KIND_MAP) return;
        for (auto &kv : src->map) {
            if (kv.first == "amdhsa.kernels" && kv.second->kind == AMD_COMGR_METADATA_KIND_LIST) {
                bool found = false;
                for (auto &dkv : dst->map) {
                    if (dkv.first == "amdhsa.kernels" && dkv.second->kind == AMD_COMGR_METADATA_KIND_LIST) {
                        for (auto &el : kv.second->list) dkv.second->list.push_back(std::move(el));
                        found = true;
                        break;
                    }
                }
                if (!found) dst->map.push_back(std::move(kv));
            }
        }
    };

    auto scan_notes = [&](uint64_t off, uint64_t sz) -> std::shared_ptr<MetaNode> {
        if (off + sz > b.size()) return nullptr;
        std::shared_ptr<MetaNode> merged;
        size_t p = off;
        size_t end = off + sz;
        while (p + sizeof(Elf64_Nhdr) <= end) {
            Elf64_Nhdr nh;
            std::memcpy(&nh, b.data() + p, sizeof(nh));
            p += sizeof(nh);
            size_t name_off = p;
            size_t name_aligned = (nh.n_namesz + 3u) & ~3u;
            if (p + name_aligned > end) break;
            p += name_aligned;
            size_t desc_off = p;
            size_t desc_aligned = (nh.n_descsz + 3u) & ~3u;
            if (p + desc_aligned > end) break;
            p += desc_aligned;

            // NT_AMDGPU_METADATA = 32, name = "AMDGPU\0"
            if (nh.n_type == 32 && nh.n_namesz >= 6 &&
                std::memcmp(b.data() + name_off, "AMDGPU", 6) == 0) {
                MsgPackReader r{b.data() + desc_off, nh.n_descsz, 0};
                merge_meta(merged, r.read());
            }
        }
        return merged;
    };

    // Scan PT_NOTE program headers first
    if (eh.e_phoff && eh.e_phnum && eh.e_phentsize >= sizeof(Elf64_Phdr)) {
        for (uint16_t i = 0; i < eh.e_phnum; ++i) {
            size_t poff = eh.e_phoff + size_t(i) * eh.e_phentsize;
            if (poff + sizeof(Elf64_Phdr) > b.size()) break;
            Elf64_Phdr ph;
            std::memcpy(&ph, b.data() + poff, sizeof(ph));
            if (ph.p_type == PT_NOTE) {
                if (auto m = scan_notes(ph.p_offset, ph.p_filesz)) return m;
            }
        }
    }
    // Fallback: SHT_NOTE section headers
    if (eh.e_shoff && eh.e_shnum && eh.e_shentsize >= sizeof(Elf64_Shdr)) {
        for (uint16_t i = 0; i < eh.e_shnum; ++i) {
            size_t soff = eh.e_shoff + size_t(i) * eh.e_shentsize;
            if (soff + sizeof(Elf64_Shdr) > b.size()) break;
            Elf64_Shdr sh;
            std::memcpy(&sh, b.data() + soff, sizeof(sh));
            if (sh.sh_type == SHT_NOTE) {
                if (auto m = scan_notes(sh.sh_offset, sh.sh_size)) return m;
            }
        }
    }
    return nullptr;
}

static amd_comgr_symbol_type_t map_elf_sym_type(unsigned st_type) {
    switch (st_type) {
        case STT_NOTYPE:  return AMD_COMGR_SYMBOL_TYPE_NOTYPE;
        case STT_OBJECT:  return AMD_COMGR_SYMBOL_TYPE_OBJECT;
        case STT_FUNC:    return AMD_COMGR_SYMBOL_TYPE_FUNC;
        case STT_SECTION: return AMD_COMGR_SYMBOL_TYPE_SECTION;
        case STT_FILE:    return AMD_COMGR_SYMBOL_TYPE_FILE;
        case STT_COMMON:  return AMD_COMGR_SYMBOL_TYPE_COMMON;
        case 10:          return AMD_COMGR_SYMBOL_TYPE_AMDGPU_HSA_KERNEL;
        default:          return AMD_COMGR_SYMBOL_TYPE_UNKNOWN;
    }
}

static std::vector<SymbolObj> parse_elf_symbols(const std::vector<uint8_t> &b) {
    std::vector<SymbolObj> out;
    if (!is_elf64(b)) return out;
    Elf64_Ehdr eh;
    std::memcpy(&eh, b.data(), sizeof(eh));
    if (!eh.e_shoff || !eh.e_shnum || eh.e_shentsize < sizeof(Elf64_Shdr)) return out;

    auto read_sh = [&](uint32_t idx, Elf64_Shdr &sh) -> bool {
        if (idx >= eh.e_shnum) return false;
        size_t off = eh.e_shoff + size_t(idx) * eh.e_shentsize;
        if (off + sizeof(Elf64_Shdr) > b.size()) return false;
        std::memcpy(&sh, b.data() + off, sizeof(sh));
        return true;
    };

    // Real Comgr skips non-global / local symbols? No — it returns SHT_DYNSYM symbols,
    // and remember: ROCclr checks `amd_comgr_symbol_get_info(sym, AMD_COMGR_SYMBOL_INFO_TYPE, &type)`
    // AND for `AMD_COMGR_SYMBOL_INFO_NAME`, does real Comgr include NUL or NOT?
    // Earlier we saw:
    //   AMD_COMGR_SYMBOL_INFO_NAME_LENGTH = strlen (without NUL)
    //   AMD_COMGR_SYMBOL_INFO_NAME = copies NAME_LENGTH bytes (plus NUL? Wait: what if caller allocates exact NAME_LENGTH bytes?!)
    // WAIT A SECOND!
    // Check `amd_comgr_symbol_get_info` for NAME_LENGTH + NAME in real Comgr!
    // (For relocatables, SHT_SYMTAB.)
    int sym_sec = -1;
    for (uint16_t i = 0; i < eh.e_shnum; ++i) {
        Elf64_Shdr sh;
        if (!read_sh(i, sh)) continue;
        if (sh.sh_type == SHT_DYNSYM) { sym_sec = i; break; }
        if (sh.sh_type == SHT_SYMTAB && sym_sec < 0) sym_sec = i;
    }
    if (sym_sec < 0) return out;
    Elf64_Shdr symsh, strsh;
    if (!read_sh(sym_sec, symsh) || !read_sh(symsh.sh_link, strsh)) return out;
    if (symsh.sh_entsize < sizeof(Elf64_Sym)) return out;
    if (symsh.sh_offset + symsh.sh_size > b.size()) return out;
    if (strsh.sh_offset + strsh.sh_size > b.size()) return out;

    size_t count = symsh.sh_size / symsh.sh_entsize;
    out.reserve(count);
    for (size_t j = 1; j < count; ++j) {
        Elf64_Sym sym;
        std::memcpy(&sym, b.data() + symsh.sh_offset + j * symsh.sh_entsize, sizeof(sym));
        SymbolObj so;
        if (sym.st_name < strsh.sh_size) {
            const char *s = reinterpret_cast<const char *>(b.data() + strsh.sh_offset + sym.st_name);
            size_t maxlen = strsh.sh_size - sym.st_name;
            size_t slen = ::strnlen(s, maxlen);
            so.name.assign(s, slen);
        }
        so.type = map_elf_sym_type(ELF64_ST_TYPE(sym.st_info));
        so.size = sym.st_size;
        so.value = sym.st_value;
        so.is_undefined = (sym.st_shndx == SHN_UNDEF);
        out.push_back(std::move(so));
    }
    return out;
}

// ---------------------------------------------------------------------------
// __CLANG_OFFLOAD_BUNDLE__ parser (raw + compressed CCB2/CCB3 via zstd)
// ---------------------------------------------------------------------------
struct BundleEntry {
    std::string id;
    uint64_t offset;
    uint64_t size;
};

static bool decompress_ccb(const uint8_t *src, size_t src_sz, std::vector<uint8_t> &dst) {
    // Compressed offload bundle header:
    //   "CCOB" (4B) | version (u16) | method (u16: 0=zlib, 1=zstd) |
    //   [v3: total_file_size u64] | uncompressed_size (u64) | hash (u64) | payload...
    if (src_sz < 24 || std::memcmp(src, "CCOB", 4) != 0) return false;
    uint16_t ver = 0, method = 0;
    std::memcpy(&ver, src + 4, 2);
    std::memcpy(&method, src + 6, 2);
    size_t hdr_sz = (ver >= 3) ? 32 : 24;
    if (src_sz < hdr_sz) return false;
    uint64_t uncomp_sz = 0;
    std::memcpy(&uncomp_sz, src + (ver >= 3 ? 16 : 8), 8);
    if (method != 1) {
        std::fprintf(stderr, "[mini-comgr] unsupported CCOB compression method %u\n", method);
        return false;
    }
    using ZstdFn = size_t (*)(void *, size_t, const void *, size_t);
    using ZstdErrFn = unsigned (*)(size_t);
    static ZstdFn p_decomp = nullptr;
    static ZstdErrFn p_iserr = nullptr;
    if (!p_decomp) {
        void *zh = dlopen("librocm_sysdeps_zstd.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!zh) zh = dlopen("libzstd.so.1", RTLD_NOW | RTLD_LOCAL);
        if (zh) {
            p_decomp = reinterpret_cast<ZstdFn>(dlsym(zh, "ZSTD_decompress"));
            p_iserr = reinterpret_cast<ZstdErrFn>(dlsym(zh, "ZSTD_isError"));
        }
    }
    if (!p_decomp) return false;
    dst.resize(uncomp_sz);
    size_t r = p_decomp(dst.data(), dst.size(), src + hdr_sz, src_sz - hdr_sz);
    if (p_iserr && p_iserr(r)) return false;
    dst.resize(r);
    return true;
}

static bool parse_offload_bundle(const uint8_t *buf, size_t sz, std::vector<BundleEntry> &entries) {
    static const char kMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
    constexpr size_t kMagicLen = 24;
    if (sz < kMagicLen + 8 || std::memcmp(buf, kMagic, kMagicLen) != 0) return false;
    uint64_t num = 0;
    std::memcpy(&num, buf + kMagicLen, 8);
    size_t p = kMagicLen + 8;
    entries.clear();
    entries.reserve(num);
    for (uint64_t i = 0; i < num; ++i) {
        if (p + 24 > sz) return false;
        uint64_t off = 0, esz = 0, idlen = 0;
        std::memcpy(&off, buf + p, 8);
        std::memcpy(&esz, buf + p + 8, 8);
        std::memcpy(&idlen, buf + p + 16, 8);
        p += 24;
        if (p + idlen > sz) return false;
        std::string id(reinterpret_cast<const char *>(buf + p), idlen);
        p += idlen;
        entries.push_back(BundleEntry{std::move(id), off, esz});
    }
    return true;
}

static std::string normalize_entry_id_to_isa(const std::string &id) {
    // Strip "hipv4-" or "hip-" prefix if present
    if (id.rfind("hipv4-", 0) == 0) return id.substr(6);
    if (id.rfind("hip-", 0) == 0) return id.substr(4);
    if (id.rfind("openmp-", 0) == 0) return id.substr(7);
    return id;
}

static bool isa_matches(const std::string &entry_isa, const std::string &req_isa) {
    if (entry_isa == req_isa) return true;
    // Match base ISA ignoring trailing :xnack / :sramecc if request has none
    auto base = [](const std::string &s) {
        auto pos = s.find(':');
        return pos == std::string::npos ? s : s.substr(0, pos);
    };
    return base(entry_isa) == base(req_isa);
}

static amd_comgr_status_t copy_str_out(const std::string &s, size_t *size, char *out) {
    if (!size) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    size_t need = s.size() + 1; // Comgr includes NUL terminator in size
    if (!out) {
        *size = need;
        return AMD_COMGR_STATUS_SUCCESS;
    }
    size_t n = std::min(*size, need);
    if (n > 0) {
        std::memcpy(out, s.c_str(), n - 1);
        out[n - 1] = '\0';
    }
    *size = need;
    return AMD_COMGR_STATUS_SUCCESS;
}

static amd_comgr_status_t copy_meta_str_out(const std::string &s, size_t *size, char *out) {
    if (!size) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    size_t need = s.size() + 1;
    if (!out) {
        *size = need;
        return AMD_COMGR_STATUS_SUCCESS;
    }
    if (*size >= need) {
        std::memcpy(out, s.c_str(), need);
        *size = need;
    } else if (*size > 0) {
        std::memcpy(out, s.c_str(), *size);
    }
    return AMD_COMGR_STATUS_SUCCESS;
}

static std::shared_ptr<MetaNode> build_gfx1151_isa_metadata(const char *isa_name) {
    auto m = MetaNode::make_map();
    auto add = [&](const char *k, const char *v) {
        m->map.emplace_back(k, MetaNode::make_str(v));
    };
    add("AddressableNumSGPRs", "106");
    add("AddressableNumVGPRs", "256");
    add("Architecture", "amdgcn");
    add("EUsPerCU", "2");
    add("Environment", "");
    m->map.emplace_back("Features", MetaNode::make_map());
    add("ImageSupport", "1");
    add("LDSBankCount", "32");
    add("LocalMemorySize", "131072");
    add("MaxFlatWorkGroupSize", "1024");
    add("MaxWavesPerCU", "32");
    add("Name", isa_name ? isa_name : "amdgcn-amd-amdhsa--gfx1151");
    add("OS", "amdhsa");
    add("Processor", "gfx1151");
    add("SGPRAllocGranule", "106");
    add("TotalNumSGPRs", "800");
    add("TotalNumVGPRs", "1536");
    add("TrapHandlerEnabled", "1");
    add("VGPRAllocGranule", "24");
    add("Vendor", "amd");
    add("Version", "1.0.0");
    return m;
}

} // namespace

// ---------------------------------------------------------------------------
// Exported C API (33 active functions + safe stubs for unused ones)
// ---------------------------------------------------------------------------
extern "C" {

void amd_comgr_get_version(size_t *major, size_t *minor) {
    if (major) *major = 3;
    if (minor) *minor = 5;
}

amd_comgr_status_t amd_comgr_status_string(amd_comgr_status_t status, const char **status_string) {
    if (!status_string) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    switch (status) {
        case AMD_COMGR_STATUS_SUCCESS: *status_string = "SUCCESS"; break;
        case AMD_COMGR_STATUS_ERROR: *status_string = "ERROR"; break;
        case AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT: *status_string = "INVALID_ARGUMENT"; break;
        case AMD_COMGR_STATUS_ERROR_OUT_OF_RESOURCES: *status_string = "OUT_OF_RESOURCES"; break;
        default: *status_string = "UNKNOWN"; break;
    }
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_get_isa_count(size_t *count) {
    if (!count) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *count = 1;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_get_isa_name(size_t index, const char **isa_name) {
    if (!isa_name || index != 0) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *isa_name = "amdgcn-amd-amdhsa--gfx1151";
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_get_isa_metadata(const char *isa_name, amd_comgr_metadata_node_t *metadata) {
    if (!isa_name || !metadata) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *metadata = wrap_meta(build_gfx1151_isa_metadata(isa_name));
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_create_data(amd_comgr_data_kind_t kind, amd_comgr_data_t *data) {
    if (!data) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    auto *d = new DataObj();
    d->kind = kind;
    data->handle = reinterpret_cast<uint64_t>(d);
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_release_data(amd_comgr_data_t data) {
    auto *d = as_data(data);
    if (!d) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    if (d->refcnt.fetch_sub(1) == 1) delete d;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_get_data_kind(amd_comgr_data_t data, amd_comgr_data_kind_t *kind) {
    auto *d = as_data(data);
    if (!d || !kind) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *kind = d->kind;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_set_data(amd_comgr_data_t data, size_t size, const char *bytes) {
    auto *d = as_data(data);
    if (!d || (!bytes && size > 0)) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    d->bytes.resize(size);
    if (size > 0) std::memcpy(d->bytes.data(), bytes, size);
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_set_data_name(amd_comgr_data_t data, const char *name) {
    auto *d = as_data(data);
    if (!d) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    d->name = name ? name : "";
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_get_data(amd_comgr_data_t data, size_t *size, char *bytes) {
    auto *d = as_data(data);
    if (!d || !size) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    if (!bytes) {
        *size = d->bytes.size();
        return AMD_COMGR_STATUS_SUCCESS;
    }
    size_t n = std::min(*size, d->bytes.size());
    if (n > 0) std::memcpy(bytes, d->bytes.data(), n);
    *size = n;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_get_data_name(amd_comgr_data_t data, size_t *size, char *name) {
    auto *d = as_data(data);
    if (!d) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    return copy_str_out(d->name, size, name);
}

amd_comgr_status_t amd_comgr_get_data_isa_name(amd_comgr_data_t data, size_t *size, char *isa_name) {
    auto *d = as_data(data);
    if (!d || !size) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    std::string isa = elf_isa_name(d->bytes);
    if (isa.empty()) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    return copy_str_out(isa, size, isa_name);
}

amd_comgr_status_t amd_comgr_get_data_metadata(amd_comgr_data_t data, amd_comgr_metadata_node_t *metadata) {
    auto *d = as_data(data);
    if (!d || !metadata) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    auto m = parse_elf_metadata(d->bytes);
    if (!m) return AMD_COMGR_STATUS_ERROR;
    *metadata = wrap_meta(std::move(m));
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_destroy_metadata(amd_comgr_metadata_node_t metadata) {
    if (!metadata.handle) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    delete reinterpret_cast<MetaHandle *>(metadata.handle);
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_create_data_set(amd_comgr_data_set_t *data_set) {
    if (!data_set) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    data_set->handle = reinterpret_cast<uint64_t>(new DataSetObj());
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_destroy_data_set(amd_comgr_data_set_t data_set) {
    auto *ds = as_ds(data_set);
    if (!ds) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    delete ds;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_data_set_add(amd_comgr_data_set_t data_set, amd_comgr_data_t data) {
    auto *ds = as_ds(data_set);
    auto *d = as_data(data);
    if (!ds || !d) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    d->refcnt.fetch_add(1);
    ds->items.push_back(d);
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_data_set_remove(amd_comgr_data_set_t data_set, amd_comgr_data_kind_t data_kind) {
    auto *ds = as_ds(data_set);
    if (!ds) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    auto it = std::remove_if(ds->items.begin(), ds->items.end(), [&](DataObj *d) {
        if (d->kind == data_kind) {
            if (d->refcnt.fetch_sub(1) == 1) delete d;
            return true;
        }
        return false;
    });
    ds->items.erase(it, ds->items.end());
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_data_count(amd_comgr_data_set_t data_set, amd_comgr_data_kind_t data_kind, size_t *count) {
    auto *ds = as_ds(data_set);
    if (!ds || !count) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    size_t c = 0;
    for (auto *d : ds->items) if (d->kind == data_kind) ++c;
    *count = c;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_data_get_data(amd_comgr_data_set_t data_set, amd_comgr_data_kind_t data_kind, size_t index, amd_comgr_data_t *data) {
    auto *ds = as_ds(data_set);
    if (!ds || !data) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    size_t c = 0;
    for (auto *d : ds->items) {
        if (d->kind == data_kind) {
            if (c == index) {
                d->refcnt.fetch_add(1);
                data->handle = reinterpret_cast<uint64_t>(d);
                return AMD_COMGR_STATUS_SUCCESS;
            }
            ++c;
        }
    }
    return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
}

amd_comgr_status_t amd_comgr_create_action_info(amd_comgr_action_info_t *action_info) {
    if (!action_info) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    action_info->handle = reinterpret_cast<uint64_t>(new ActionInfoObj());
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_destroy_action_info(amd_comgr_action_info_t action_info) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    delete ai;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_info_set_isa_name(amd_comgr_action_info_t action_info, const char *isa_name) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    ai->isa_name = isa_name ? isa_name : "";
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_info_get_isa_name(amd_comgr_action_info_t action_info, size_t *size, char *isa_name) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    return copy_str_out(ai->isa_name, size, isa_name);
}

amd_comgr_status_t amd_comgr_action_info_set_language(amd_comgr_action_info_t action_info, amd_comgr_language_t language) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    ai->language = language;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_info_get_language(amd_comgr_action_info_t action_info, amd_comgr_language_t *language) {
    auto *ai = as_ai(action_info);
    if (!ai || !language) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *language = ai->language;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_info_set_option_list(amd_comgr_action_info_t action_info, const char *options[], size_t count) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    ai->options.clear();
    for (size_t i = 0; i < count; ++i) ai->options.emplace_back(options[i] ? options[i] : "");
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_info_set_bundle_entry_ids(amd_comgr_action_info_t action_info, const char *bundle_entry_ids[], size_t count) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    ai->bundle_entry_ids.clear();
    for (size_t i = 0; i < count; ++i) ai->bundle_entry_ids.emplace_back(bundle_entry_ids[i] ? bundle_entry_ids[i] : "");
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_info_set_logging(amd_comgr_action_info_t action_info, bool logging) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    ai->logging = logging;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_action_info_set_working_directory_path(amd_comgr_action_info_t action_info, const char *path) {
    auto *ai = as_ai(action_info);
    if (!ai) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    ai->workdir = path ? path : "";
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_do_action(amd_comgr_action_kind_t kind,
                                       amd_comgr_action_info_t info,
                                       amd_comgr_data_set_t input,
                                       amd_comgr_data_set_t result) {
    auto *ai = as_ai(info);
    auto *in = as_ds(input);
    auto *out = as_ds(result);
    if (!ai || !in || !out) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;

    auto add_blob = [&](amd_comgr_data_kind_t dk, const char *name, const uint8_t *ptr, size_t sz) {
        auto *d = new DataObj();
        d->kind = dk;
        d->name = name ? name : "";
        if (ptr && sz) {
            d->bytes.resize(sz);
            std::memcpy(d->bytes.data(), ptr, sz);
        }
        out->items.push_back(d);
    };

    // Fast path for ROCclr's built-in blit kernel compile pipeline (actions 12 -> 3 -> 4 -> 7)
    if (kind == AMD_COMGR_ACTION_COMPILE_SOURCE_WITH_DEVICE_LIBS_TO_BC ||
        kind == AMD_COMGR_ACTION_LINK_BC_TO_BC) {
        static const uint8_t dummy_bc[] = {'B', 'C', 0xc0, 0xde};
        add_blob(AMD_COMGR_DATA_KIND_BC, "blit.bc", dummy_bc, sizeof(dummy_bc));
        if (ai->logging) add_blob(AMD_COMGR_DATA_KIND_LOG, "log", nullptr, 0);
        return AMD_COMGR_STATUS_SUCCESS;
    }
    if (kind == AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE) {
        static const uint8_t dummy_o[] = {0x7f, 'E', 'L', 'F'};
        add_blob(AMD_COMGR_DATA_KIND_RELOCATABLE, "blit.o", dummy_o, sizeof(dummy_o));
        if (ai->logging) add_blob(AMD_COMGR_DATA_KIND_LOG, "log", nullptr, 0);
        return AMD_COMGR_STATUS_SUCCESS;
    }
    if (kind == AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE ||
        kind == AMD_COMGR_ACTION_COMPILE_SOURCE_TO_EXECUTABLE) {
        add_blob(AMD_COMGR_DATA_KIND_EXECUTABLE, "blit.so", kBlitGfx1151Elf, sizeof(kBlitGfx1151Elf));
        if (ai->logging) add_blob(AMD_COMGR_DATA_KIND_LOG, "log", nullptr, 0);
        return AMD_COMGR_STATUS_SUCCESS;
    }

    // Offload unbundling (action 15)
    if (kind == AMD_COMGR_ACTION_UNBUNDLE) {
        for (auto *d : in->items) {
            const uint8_t *buf = d->bytes.data();
            size_t sz = d->bytes.size();
            std::vector<uint8_t> decomp;
            if (sz >= 4 && std::memcmp(buf, "CCOB", 4) == 0) {
                if (!decompress_ccb(buf, sz, decomp)) return AMD_COMGR_STATUS_ERROR;
                buf = decomp.data();
                sz = decomp.size();
            }
            std::vector<BundleEntry> entries;
            if (!parse_offload_bundle(buf, sz, entries)) return AMD_COMGR_STATUS_ERROR;

            amd_comgr_data_kind_t out_kind =
                (d->kind == AMD_COMGR_DATA_KIND_BC_BUNDLE) ? AMD_COMGR_DATA_KIND_BC :
                (d->kind == AMD_COMGR_DATA_KIND_AR_BUNDLE) ? AMD_COMGR_DATA_KIND_AR :
                AMD_COMGR_DATA_KIND_EXECUTABLE;

            for (const auto &req_id : ai->bundle_entry_ids) {
                std::string req_isa = normalize_entry_id_to_isa(req_id);
                const BundleEntry *matched = nullptr;
                for (const auto &e : entries) {
                    if (e.id == req_id || isa_matches(normalize_entry_id_to_isa(e.id), req_isa)) {
                        matched = &e;
                        break;
                    }
                }
                std::string out_name = d->name + "-" + req_id + ".o";
                if (matched && matched->size > 0 && matched->offset + matched->size <= sz) {
                    add_blob(out_kind, out_name.c_str(), buf + matched->offset, matched->size);
                } else {
                    add_blob(out_kind, out_name.c_str(), nullptr, 0);
                }
            }
        }
        return AMD_COMGR_STATUS_SUCCESS;
    }

    std::fprintf(stderr, "FATAL [mini-comgr]: unsupported amd_comgr_do_action kind=%d\n", int(kind));
    std::abort();
}

amd_comgr_status_t amd_comgr_lookup_code_object(amd_comgr_data_t data,
                                                amd_comgr_code_object_info_t *info_list,
                                                size_t info_list_size) {
    auto *d = as_data(data);
    if (!d || (!info_list && info_list_size > 0)) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;

    for (size_t i = 0; i < info_list_size; ++i) {
        info_list[i].offset = 0;
        info_list[i].size = 0;
    }

    // Raw ELF case
    if (is_elf64(d->bytes)) {
        std::string isa = elf_isa_name(d->bytes);
        for (size_t i = 0; i < info_list_size; ++i) {
            if (info_list[i].isa && isa_matches(isa, info_list[i].isa)) {
                info_list[i].offset = 0;
                info_list[i].size = d->bytes.size();
            }
        }
        return AMD_COMGR_STATUS_SUCCESS;
    }

    // Offload bundle case
    std::vector<BundleEntry> entries;
    if (!parse_offload_bundle(d->bytes.data(), d->bytes.size(), entries)) {
        return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < info_list_size; ++i) {
        if (!info_list[i].isa) continue;
        std::string req = info_list[i].isa;
        for (const auto &e : entries) {
            if (isa_matches(normalize_entry_id_to_isa(e.id), req)) {
                info_list[i].offset = e.offset;
                info_list[i].size = e.size;
                break;
            }
        }
    }
    return AMD_COMGR_STATUS_SUCCESS;
}

// Metadata inspection
amd_comgr_status_t amd_comgr_get_metadata_kind(amd_comgr_metadata_node_t metadata, amd_comgr_metadata_kind_t *kind) {
    auto *n = unwrap_meta(metadata);
    if (!n || !kind) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *kind = n->kind;
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_get_metadata_string(amd_comgr_metadata_node_t metadata, size_t *size, char *string) {
    auto *n = unwrap_meta(metadata);
    if (!n || n->kind != AMD_COMGR_METADATA_KIND_STRING) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    return copy_meta_str_out(n->str, size, string);
}

amd_comgr_status_t amd_comgr_get_metadata_map_size(amd_comgr_metadata_node_t metadata, size_t *size) {
    auto *n = unwrap_meta(metadata);
    if (!n || n->kind != AMD_COMGR_METADATA_KIND_MAP || !size) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *size = n->map.size();
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_iterate_map_metadata(
    amd_comgr_metadata_node_t metadata,
    amd_comgr_status_t (*callback)(amd_comgr_metadata_node_t key, amd_comgr_metadata_node_t value, void *user_data),
    void *user_data) {
    auto *n = unwrap_meta(metadata);
    if (!n || n->kind != AMD_COMGR_METADATA_KIND_MAP || !callback) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    for (const auto &kv : n->map) {
        auto kh = wrap_meta(MetaNode::make_str(kv.first));
        auto vh = wrap_meta(kv.second);
        // Real Comgr ignores non-success callback returns and continues iterating all map entries!
        (void)callback(kh, vh, user_data);
        amd_comgr_destroy_metadata(kh);
        amd_comgr_destroy_metadata(vh);
    }
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_metadata_lookup(amd_comgr_metadata_node_t metadata, const char *key, amd_comgr_metadata_node_t *value) {
    auto *n = unwrap_meta(metadata);
    if (!n || n->kind != AMD_COMGR_METADATA_KIND_MAP || !key || !value) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    for (const auto &kv : n->map) {
        if (kv.first == key) {
            *value = wrap_meta(kv.second);
            return AMD_COMGR_STATUS_SUCCESS;
        }
    }
    return AMD_COMGR_STATUS_ERROR;
}

amd_comgr_status_t amd_comgr_get_metadata_list_size(amd_comgr_metadata_node_t metadata, size_t *size) {
    auto *n = unwrap_meta(metadata);
    if (!n || n->kind != AMD_COMGR_METADATA_KIND_LIST || !size) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    *size = n->list.size();
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_index_list_metadata(amd_comgr_metadata_node_t metadata, size_t index, amd_comgr_metadata_node_t *value) {
    auto *n = unwrap_meta(metadata);
    if (!n || n->kind != AMD_COMGR_METADATA_KIND_LIST || !value || index >= n->list.size()) {
        return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    }
    *value = wrap_meta(n->list[index]);
    return AMD_COMGR_STATUS_SUCCESS;
}

// Symbol inspection
amd_comgr_status_t amd_comgr_iterate_symbols(
    amd_comgr_data_t data,
    amd_comgr_status_t (*callback)(amd_comgr_symbol_t symbol, void *user_data),
    void *user_data) {
    auto *d = as_data(data);
    if (!d || !callback) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    auto syms = parse_elf_symbols(d->bytes);
    for (auto &s : syms) {
        amd_comgr_symbol_t h{reinterpret_cast<uint64_t>(&s)};
        amd_comgr_status_t st = callback(h, user_data);
        if (st != AMD_COMGR_STATUS_SUCCESS) return st;
    }
    return AMD_COMGR_STATUS_SUCCESS;
}

amd_comgr_status_t amd_comgr_symbol_lookup(amd_comgr_data_t data, const char *name, amd_comgr_symbol_t *symbol) {
    auto *d = as_data(data);
    if (!d || !name || !symbol) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    auto syms = parse_elf_symbols(d->bytes);
    for (auto &s : syms) {
        if (s.name == name) {
            auto *copy = new SymbolObj(std::move(s));
            symbol->handle = reinterpret_cast<uint64_t>(copy);
            return AMD_COMGR_STATUS_SUCCESS;
        }
    }
    return AMD_COMGR_STATUS_ERROR;
}

amd_comgr_status_t amd_comgr_symbol_get_info(amd_comgr_symbol_t symbol, amd_comgr_symbol_info_t attribute, void *value) {
    auto *s = as_sym(symbol);
    if (!s || !value) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    switch (attribute) {
        case AMD_COMGR_SYMBOL_INFO_NAME_LENGTH:
            *reinterpret_cast<uint64_t *>(value) = s->name.size();
            return AMD_COMGR_STATUS_SUCCESS;
        case AMD_COMGR_SYMBOL_INFO_NAME:
            // Note: Comgr spec says caller allocates NAME_LENGTH + 1 bytes;
            // write name + NUL.
            std::memcpy(value, s->name.c_str(), s->name.size() + 1);
            return AMD_COMGR_STATUS_SUCCESS;
        case AMD_COMGR_SYMBOL_INFO_TYPE:
            *reinterpret_cast<amd_comgr_symbol_type_t *>(value) = s->type;
            return AMD_COMGR_STATUS_SUCCESS;
        case AMD_COMGR_SYMBOL_INFO_SIZE:
            *reinterpret_cast<uint64_t *>(value) = s->size;
            return AMD_COMGR_STATUS_SUCCESS;
        case AMD_COMGR_SYMBOL_INFO_IS_UNDEFINED:
            *reinterpret_cast<bool *>(value) = s->is_undefined;
            return AMD_COMGR_STATUS_SUCCESS;
        case AMD_COMGR_SYMBOL_INFO_VALUE:
            *reinterpret_cast<uint64_t *>(value) = s->value;
            return AMD_COMGR_STATUS_SUCCESS;
        default:
            return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    }
}

amd_comgr_status_t amd_comgr_demangle_symbol_name(amd_comgr_data_t mangled, amd_comgr_data_t *demangled) {
    auto *m = as_data(mangled);
    if (!m || !demangled) return AMD_COMGR_STATUS_ERROR_INVALID_ARGUMENT;
    auto *out = new DataObj();
    out->kind = AMD_COMGR_DATA_KIND_BYTES;
    out->bytes = m->bytes;
    demangled->handle = reinterpret_cast<uint64_t>(out);
    return AMD_COMGR_STATUS_SUCCESS;
}

} // extern "C"
