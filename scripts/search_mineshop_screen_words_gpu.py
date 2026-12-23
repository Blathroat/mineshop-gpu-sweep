from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time

import numpy as np
import requests
from numba import cuda
from numba.cuda.cudadrv import driver as nb_driver


PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
POOL_PATH = DATA_DIR / "reading-order-pool.json"
SCREEN_PATH = DATA_DIR / "video-onscreen-words.json"
WORDLIST_PATH = DATA_DIR / "bip39" / "english.txt"
SEARCH_DIR = PROJECT / "state"
LOG_PATH = SEARCH_DIR / "sweep.tsv"
BACKUP_LOG_PATH = PROJECT.parent / "mineshop-sweep-state-backup.tsv"
MANIFEST_PATH = SEARCH_DIR / "manifest.json"
HIT_PATH = PROJECT / "mineshop-screen-word-hit.txt"
VENDOR_CU = PROJECT / "vendor" / "bip39_passphrase_engine.cu"

UPSTREAM_COMMIT = "14d7f778a800746599d45180ba4b1e41a347f42e"
UPSTREAM_CU_URL = (
    "https://raw.githubusercontent.com/floflo777/open-crypto-puzzles/"
    f"{UPSTREAM_COMMIT}/engines/bip39_passphrase_engine.cu"
)
UPSTREAM_CU_SHA256 = "e4315f999ea4bf7a0e1512850a4c9f2ac849f94a04a89f37deb7ed9396199157"
TARGET_ADDRESS = "0x9c2f44efad0c1e852a09df9939e6daf061140caf"
ALREADY_TESTED_FLOATERS = {"atom", "link", "basic", "token", "dash", "build"}
BATCH_SIZE = 1_048_576
BLOCK_SIZE = 128


PRELUDE = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef short int16_t;
typedef long long int64_t;
__device__ __forceinline__ void *gpu_memcpy(void *destination, const void *source, uint64_t count) {
    uint8_t *dst = (uint8_t *)destination;
    const uint8_t *src = (const uint8_t *)source;
    for (uint64_t i = 0; i < count; ++i) dst[i] = src[i];
    return destination;
}
__device__ __forceinline__ void *gpu_memset(void *destination, int value, uint64_t count) {
    uint8_t *dst = (uint8_t *)destination;
    for (uint64_t i = 0; i < count; ++i) dst[i] = (uint8_t)value;
    return destination;
}
"""


KERNELS = r"""
__device__ __forceinline__ int check_and_derive(
    const uint32_t seed_words[12],
    const uint8_t *word_data,
    const uint8_t *word_lengths,
    const uint8_t *target,
    int *is_valid) {
    uint32_t entropy[4] = {0, 0, 0, 0};
    for (int bit = 0; bit < 128; ++bit) {
        int word = bit / 11;
        int word_bit = 10 - (bit % 11);
        uint32_t value = (seed_words[word] >> word_bit) & 1u;
        entropy[bit / 32] |= value << (31 - (bit % 32));
    }
    uint32_t sha_state[8] = {SHA256_H0, SHA256_H1, SHA256_H2, SHA256_H3,
                             SHA256_H4, SHA256_H5, SHA256_H6, SHA256_H7};
    uint32_t sha_block[16] = {entropy[0], entropy[1], entropy[2], entropy[3],
                              0x80000000u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128u};
    sha256_compress(sha_state, sha_block);
    uint8_t checksum = (uint8_t)(sha_state[0] >> 24);
    if ((checksum >> 4) != (seed_words[11] & 15u)) {
        *is_valid = 0;
        return 0;
    }
    *is_valid = 1;
    uint8_t mnemonic[160];
    int position = 0;
    for (int w = 0; w < 12; ++w) {
        if (w) mnemonic[position++] = ' ';
        uint32_t index = seed_words[w];
        uint8_t length = word_lengths[index];
        for (int c = 0; c < (int)length; ++c)
            mnemonic[position++] = word_data[index * 9 + c];
    }
    const uint8_t salt[8] = {'m','n','e','m','o','n','i','c'};
    uint8_t seed[64];
    pbkdf2_sha512(mnemonic, position, salt, 8, 2048, seed);
    uint8_t address[20];
    eth_derive(seed, address);
    for (int i = 0; i < 20; ++i)
        if (address[i] != target[i]) return 0;
    return 1;
}

extern "C" __global__ void verify_direct(
    const int *indices, int count,
    const uint8_t *word_data, const uint8_t *word_lengths,
    const uint8_t *target, int *matches) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= count) return;
    uint32_t seed_words[12];
    for (int w = 0; w < 12; ++w)
        seed_words[w] = (uint32_t)indices[tid * 12 + w];
    int valid = 0;
    matches[tid] = check_and_derive(seed_words, word_data, word_lengths, target, &valid);
}

extern "C" __global__ void search_screen_range(
    const uint16_t *video_configs,
    int video_config_count,
    const uint16_t *post_sets,
    const uint16_t *screen_words,
    int screen_word_count,
    const uint8_t *word_data,
    const uint8_t *word_lengths,
    const uint8_t *target,
    uint64_t global_start,
    int count,
    int dutch_index,
    int fog_index,
    int parrot_index,
    int fork_index,
    int *match,
    int *valid_counts) {
    __shared__ int valid_in_block;
    if (threadIdx.x == 0) valid_in_block = 0;
    __syncthreads();

    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid < count) {
        const uint64_t per_video_config = 816ULL * 5ULL;
        const uint64_t per_screen_word = (uint64_t)video_config_count * per_video_config;
        uint64_t global_index = global_start + (uint64_t)tid;
        uint64_t screen_index = global_index / per_screen_word;
        if (screen_index < (uint64_t)screen_word_count) {
            uint64_t within_word = global_index - screen_index * per_screen_word;
            int video_index = (int)(within_word / per_video_config);
            int post_variant = (int)(within_word % per_video_config);
            int post_set_index = post_variant / 5;
            int fork_choice = post_variant % 5;

            const uint16_t *config = video_configs + video_index * 12;
            const uint16_t *post_words = post_sets + post_set_index * 4;
            uint32_t seed_words[12];
            for (int i = 0; i < 12; ++i) seed_words[i] = 0xffffffffu;
            seed_words[0] = (uint32_t)dutch_index;
            seed_words[4] = (uint32_t)fog_index;
            seed_words[11] = (uint32_t)parrot_index;

            int coin_slot = (int)config[0];
            for (int i = 0; i < 3; ++i) {
                int slot = (int)config[1 + i];
                seed_words[slot] = (uint32_t)config[4 + i];
            }
            seed_words[coin_slot] = (uint32_t)screen_words[screen_index];

            int next_post_word = 0;
            for (int i = 0; i < 5; ++i) {
                int slot = (int)config[7 + i];
                if (i == fork_choice) {
                    seed_words[slot] = (uint32_t)fork_index;
                } else {
                    seed_words[slot] = (uint32_t)post_words[next_post_word];
                    ++next_post_word;
                }
            }

            int complete = 1;
            for (int i = 0; i < 12; ++i)
                if (seed_words[i] == 0xffffffffu) complete = 0;
            if (complete) {
                int is_valid = 0;
                int found = check_and_derive(seed_words, word_data, word_lengths,
                                             target, &is_valid);
                if (is_valid) atomicAdd(&valid_in_block, 1);
                if (found) atomicExch(match, tid);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) valid_counts[blockIdx.x] = valid_in_block;
}
"""


def get_nvrtc():
    if os.name == "nt":
        torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
        cuda_bin = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64")
        os.environ["PATH"] = str(torch_lib) + os.pathsep + str(cuda_bin) + os.pathsep + os.environ["PATH"]
        dll_dirs = [os.add_dll_directory(str(path)) for path in (cuda_bin, torch_lib)]
        return ctypes.WinDLL(str(torch_lib / "nvrtc64_130_0.dll")), dll_dirs
    import torch
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    candidates = sorted(torch_lib.glob("libnvrtc.so*"))
    candidates += [Path(p) for p in (
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
    ) if Path(p).exists()]
    if not candidates:
        raise RuntimeError("could not locate libnvrtc.so under torch/lib or /usr/local/cuda")
    if str(torch_lib) not in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        os.environ["LD_LIBRARY_PATH"] = str(torch_lib) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
    return ctypes.CDLL(str(candidates[0])), []


def compile_ptx(source: str) -> bytes:
    nvrtc, dll_dirs = get_nvrtc()
    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcGetErrorString.argtypes = [ctypes.c_int]
    nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p

    handle = ctypes.c_void_p()
    code = source.encode("utf-8")
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(handle), code, b"mineshop_bip39.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(nvrtc.nvrtcGetErrorString(rc).decode())
    cc_major, cc_minor = cuda.get_current_device().compute_capability
    arch = f"compute_{int(cc_major)}{int(cc_minor)}".encode("ascii")
    opts = [b"--gpu-architecture=" + arch, b"--std=c++14"]
    options = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(handle, len(options), options)
    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(handle, ctypes.byref(log_size))
    log = ctypes.create_string_buffer(log_size.value or 1)
    nvrtc.nvrtcGetProgramLog(handle, log)
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(handle))
        raise RuntimeError(f"NVRTC compile failed {rc}: {log.value.decode('utf-8', 'replace')}")
    ptx_size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(handle, ctypes.byref(ptx_size))
    ptx = ctypes.create_string_buffer(ptx_size.value)
    nvrtc.nvrtcGetPTX(handle, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(handle))
    if os.name == "nt" and len(dll_dirs) != 2:
        raise RuntimeError("NVRTC DLL search paths were not retained")
    return ptx.raw


def load_engine_source() -> tuple[str, str]:
    if VENDOR_CU.exists():
        raw = VENDOR_CU.read_bytes()
        source = raw.decode("utf-8")
    else:
        response = requests.get(UPSTREAM_CU_URL, timeout=(15, 60))
        response.raise_for_status()
        raw = response.content
        source = response.text
    digest = hashlib.sha256(raw).hexdigest()
    if digest != UPSTREAM_CU_SHA256:
        raise RuntimeError(f"upstream CUDA source hash changed unexpectedly: {digest}")
    start = source.index("/* ================================================================\n * PART 2: SHA-256")
    end = source.index("/* ================================================================\n * PART 10: English BIP39 wordlist storage")
    device = source[start:end]
    old_path = "__constant__ uint32_t c_path[8]      = {84u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};"
    new_path = "__constant__ uint32_t c_path[8]      = {44u, 60u, 0u, 0u, 0u, 0u, 0u, 0u};"
    if old_path not in device:
        raise RuntimeError("could not set the CUDA BIP32 path to the ETH default")
    device = device.replace(old_path, new_path)
    device = device.replace("memcpy(", "gpu_memcpy(").replace("memset(", "gpu_memset(")
    if "size_t" in device:
        raise RuntimeError("unexpected size_t use in the CUDA device routines")
    return PRELUDE + device + KERNELS, digest


def load_pools(words: list[str]) -> tuple[list[tuple], list[tuple], list[str], dict[str, int], dict[str, int]]:
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    screen_data = json.loads(SCREEN_PATH.read_text(encoding="utf-8"))
    word_index = {word: i for i, word in enumerate(words)}
    pre = pool["video_pre_fog"]
    mid = pool["video_between_fog_and_parrot"]
    post = pool["post_reading_order_after_dutch"]
    order = {word: index for index, word in enumerate(post)}
    post_free = [word for word in post if word != "fiber"]

    screen_words = list(dict.fromkeys(screen_data["onscreen_not_in_pool"]))
    screen_words = [word for word in screen_words if word not in ALREADY_TESTED_FLOATERS]
    if len(screen_words) != 103:
        raise RuntimeError(f"expected 103 untested on-screen floaters, found {len(screen_words)}")
    if set(screen_words) & (set(pre) | set(mid) | set(post) | {"dutch", "fog", "parrot", "fork"}):
        raise RuntimeError("on-screen floater list overlaps an existing pool or anchor")
    if any(word not in word_index for word in screen_words):
        missing = sorted(set(screen_words) - set(word_index))
        raise RuntimeError(f"on-screen floater is not in BIP39 English: {missing}")
    return pre, mid, screen_words, word_index, order


def build_video_configs(pre: list[str], mid: list[str], word_index: dict[str, int]) -> np.ndarray:
    pre_slots = (1, 2, 3)
    mid_slots = (5, 6, 7, 8, 9, 10)
    anchors = {0, 4, 11}
    configs = []
    for pre_count in range(4):
        mid_count = 4 - pre_count
        for selected_pre_slots in itertools.combinations(pre_slots, pre_count):
            for selected_mid_slots in itertools.combinations(mid_slots, mid_count):
                video_slots = selected_pre_slots + selected_mid_slots
                post_slots = tuple(slot for slot in range(12) if slot not in anchors and slot not in video_slots)
                if len(post_slots) != 5:
                    raise RuntimeError("video layout did not leave five post slots")
                for coin_slot in video_slots:
                    pool_pre_slots = tuple(slot for slot in selected_pre_slots if slot != coin_slot)
                    pool_mid_slots = tuple(slot for slot in selected_mid_slots if slot != coin_slot)
                    if len(pool_mid_slots) > 2:
                        continue
                    pool_slots = pool_pre_slots + pool_mid_slots
                    pre_rows = itertools.combinations(pre, len(pool_pre_slots))
                    for pre_row in pre_rows:
                        for mid_row in itertools.combinations(mid, len(pool_mid_slots)):
                            video_words = tuple(word_index[word] for word in pre_row + mid_row)
                            row = (
                                coin_slot,
                                *pool_slots,
                                *video_words,
                                *post_slots,
                            )
                            if len(row) != 12:
                                raise RuntimeError("malformed video configuration")
                            configs.append(row)
    if len(configs) != 85350:
        raise RuntimeError(f"video configuration count changed unexpectedly: {len(configs)}")
    return np.asarray(configs, dtype=np.uint16)


def build_post_sets(post: list[str], order: dict[str, int], word_index: dict[str, int]) -> np.ndarray:
    post_free = [word for word in post if word != "fiber"]
    sets = []
    for choice in itertools.combinations(post_free, 3):
        ordered = sorted([*choice, "fiber"], key=lambda word: order[word])
        sets.append(tuple(word_index[word] for word in ordered))
    if len(sets) != 816:
        raise RuntimeError(f"post combination count changed unexpectedly: {len(sets)}")
    return np.asarray(sets, dtype=np.uint16)


def word_bytes(words: list[str]) -> tuple[bytes, bytes]:
    flat = b"".join(word.encode("ascii").ljust(9, b"\0") for word in words)
    lengths = bytes(len(word) for word in words)
    if len(flat) != 2048 * 9 or len(lengths) != 2048:
        raise RuntimeError("BIP39 wordlist has an unexpected shape")
    return flat, lengths


def make_seed_words(ordinal: int, config_array: np.ndarray, post_array: np.ndarray,
                    screen_indices: list[int], word_count: int,
                    dutch: int, fog: int, parrot: int, fork: int) -> list[int]:
    config_count = len(config_array)
    per_word = config_count * 816 * 5
    screen_index = ordinal // per_word
    within = ordinal % per_word
    video_index = within // (816 * 5)
    post_variant = within % (816 * 5)
    post_set = post_variant // 5
    fork_choice = post_variant % 5
    if not (0 <= screen_index < word_count):
        raise ValueError("candidate ordinal points outside the screen word list")
    config = config_array[video_index]
    seed = [-1] * 12
    seed[0], seed[4], seed[11] = dutch, fog, parrot
    for i in range(3):
        seed[int(config[1 + i])] = int(config[4 + i])
    seed[int(config[0])] = screen_indices[screen_index]
    slots = [int(config[7 + i]) for i in range(5)]
    post_words = [int(x) for x in post_array[post_set]]
    next_word = 0
    for i, slot in enumerate(slots):
        if i == fork_choice:
            seed[slot] = fork
        else:
            seed[slot] = post_words[next_word]
            next_word += 1
    if len(post_words) != next_word or any(value < 0 for value in seed):
        raise RuntimeError("candidate reconstruction did not fill all twelve positions")
    return seed


def checksum_valid(seed: list[int]) -> bool:
    packed = 0
    for index in seed:
        packed = (packed << 11) | index
    entropy = ((packed >> 4) & ((1 << 128) - 1)).to_bytes(16, "big")
    expected = hashlib.sha256(entropy).digest()[0] >> 4
    return expected == (packed & 15)


def derive_cpu_address(mnemonic: str) -> str:
    from bip_utils import Bip39SeedGenerator, Bip44, Bip44Changes, Bip44Coins

    seed = Bip39SeedGenerator(mnemonic).Generate()
    return (
        Bip44.FromSeed(seed, Bip44Coins.ETHEREUM)
        .Purpose().Coin().Account(0)
        .Change(Bip44Changes.CHAIN_EXT).AddressIndex(0)
        .PublicKey().ToAddress().lower()
    )


def selftest(module, configs: np.ndarray, post_sets: np.ndarray,
             words: list[str], word_index: dict[str, int], word_data: bytes,
             word_lengths: bytes, screen_words: list[str]) -> None:
    target = bytes.fromhex("9858effd232b4033e47d90003d41ec34ecaeda94")
    valid_words = [word_index["abandon"]] * 11 + [word_index["about"]]
    invalid_words = [word_index["abandon"]] * 12
    direct = run_direct(module, [valid_words, invalid_words], word_data, word_lengths, target)
    if direct.tolist() != [1, 0]:
        raise RuntimeError(f"GPU known-answer and checksum test failed: {direct.tolist()}")

    screen_indices = [word_index[word] for word in screen_words]
    anchors = [word_index[word] for word in ("dutch", "fog", "parrot", "fork")]
    config_count = len(configs)
    per_word = config_count * 816 * 5
    per_config = 816 * 5
    sample_points = [
        (0, 0),
        (config_count // 2, len(screen_words) // 2),
        (config_count - 1, len(screen_words) - 1),
    ]
    for config_index, screen_index in sample_points:
        base = screen_index * per_word + config_index * per_config
        witness = None
        for ordinal in range(base, base + per_config):
            candidate = make_seed_words(
                ordinal, configs, post_sets, screen_indices,
                len(screen_words), *anchors,
            )
            if checksum_valid(candidate):
                witness = (ordinal, candidate)
                break
        if witness is None:
            raise RuntimeError(
                f"could not construct a synthetic witness for video config {config_index}"
            )
        witness_ordinal, candidate = witness
        mnemonic = " ".join(words[index] for index in candidate)
        witness_address = derive_cpu_address(mnemonic)
        buffers = create_search_buffers(
            configs, post_sets, screen_indices, word_data, word_lengths,
            bytes.fromhex(witness_address[2:]),
        )
        found, valid_count = run_search_range(
            module, buffers, len(screen_words), witness_ordinal, 1, anchors,
        )
        if found != 0 or valid_count != 1:
            raise RuntimeError(
                f"GPU enumerator witness failed at candidate {witness_ordinal}, "
                f"found={found}, checksum_valid={valid_count}"
            )
    print(
        "GPU known-answer and invalid-checksum checks passed; "
        "three generated witnesses across the candidate range passed",
        flush=True,
    )


def run_direct(module, candidate_words: list[list[int]], word_data: bytes,
               word_lengths: bytes, target: bytes) -> np.ndarray:
    count = len(candidate_words)
    indices = cuda.to_device(np.asarray(candidate_words, dtype=np.int32))
    device_words = cuda.to_device(np.frombuffer(word_data, dtype=np.uint8))
    device_lengths = cuda.to_device(np.frombuffer(word_lengths, dtype=np.uint8))
    device_target = cuda.to_device(np.frombuffer(target, dtype=np.uint8))
    matches = cuda.device_array(count, dtype=np.int32)
    function = module.get_function("verify_direct")
    args = [
        ctypes.c_void_p(indices.device_ctypes_pointer.value), ctypes.c_int(count),
        ctypes.c_void_p(device_words.device_ctypes_pointer.value),
        ctypes.c_void_p(device_lengths.device_ctypes_pointer.value),
        ctypes.c_void_p(device_target.device_ctypes_pointer.value),
        ctypes.c_void_p(matches.device_ctypes_pointer.value),
    ]
    context = cuda.current_context()
    nb_driver.launch_kernel(function.handle, (count + 127) // 128, 1, 1,
                            128, 1, 1, 0, 0, args)
    context.synchronize()
    return matches.copy_to_host()


def create_search_buffers(configs, post_sets, screen_indices, word_data,
                          word_lengths, target):
    return {
        "config_count": len(configs),
        "configs": cuda.to_device(configs.reshape(-1)),
        "posts": cuda.to_device(post_sets.reshape(-1)),
        "screen_words": cuda.to_device(np.asarray(screen_indices, dtype=np.uint16)),
        "word_data": cuda.to_device(np.frombuffer(word_data, dtype=np.uint8)),
        "word_lengths": cuda.to_device(np.frombuffer(word_lengths, dtype=np.uint8)),
        "target": cuda.to_device(np.frombuffer(target, dtype=np.uint8)),
        "match": cuda.to_device(np.asarray([-1], dtype=np.int32)),
        "valid": cuda.device_array(
            (BATCH_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE,
            dtype=np.int32,
        ),
    }


def run_search_range(module, buffers, screen_word_count,
                     global_start, count, anchors):
    blocks = (count + BLOCK_SIZE - 1) // BLOCK_SIZE
    buffers["match"].copy_to_device(np.asarray([-1], dtype=np.int32))
    function = module.get_function("search_screen_range")
    args = [
        ctypes.c_void_p(buffers["configs"].device_ctypes_pointer.value),
        ctypes.c_int(buffers["config_count"]),
        ctypes.c_void_p(buffers["posts"].device_ctypes_pointer.value),
        ctypes.c_void_p(buffers["screen_words"].device_ctypes_pointer.value),
        ctypes.c_int(screen_word_count),
        ctypes.c_void_p(buffers["word_data"].device_ctypes_pointer.value),
        ctypes.c_void_p(buffers["word_lengths"].device_ctypes_pointer.value),
        ctypes.c_void_p(buffers["target"].device_ctypes_pointer.value),
        ctypes.c_uint64(global_start),
        ctypes.c_int(count),
        *(ctypes.c_int(int(value)) for value in anchors),
        ctypes.c_void_p(buffers["match"].device_ctypes_pointer.value),
        ctypes.c_void_p(buffers["valid"].device_ctypes_pointer.value),
    ]
    context = cuda.current_context()
    nb_driver.launch_kernel(function.handle, blocks, 1, 1,
                            BLOCK_SIZE, 1, 1, 0, 0, args)
    context.synchronize()
    found = int(buffers["match"].copy_to_host()[0])
    valid_count = int(buffers["valid"][:blocks].copy_to_host().sum(dtype=np.int64))
    return found, valid_count


def load_completed_words() -> set[str]:
    if not LOG_PATH.exists() and BACKUP_LOG_PATH.exists():
        SEARCH_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BACKUP_LOG_PATH, LOG_PATH)
    elif LOG_PATH.exists():
        shutil.copyfile(LOG_PATH, BACKUP_LOG_PATH)
    if not LOG_PATH.exists():
        return set()
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    if not lines:
        return set()
    if lines[0].split("\t") != ["index", "word", "arrangements", "checksum_valid", "seconds", "result"]:
        raise RuntimeError("search log schema does not match this runner")
    complete = set()
    for row in lines[1:]:
        fields = row.split("\t")
        if len(fields) == 6 and fields[5] in {"no_match", "hit"}:
            complete.add(fields[1])
    return complete


def write_manifest(source_hash, screen_words, config_count):
    per_word = config_count * 816 * 5
    total = per_word * len(screen_words)
    value = {
        "dataset": "mineshop_video/w4mpiuBP_aY/searches/onscreen_floats_ro1",
        "date_local": "2026-12-23",
        "timezone": "Asia/Shanghai",
        "target_address": TARGET_ADDRESS,
        "source_repository": "https://github.com/floflo777/open-crypto-puzzles",
        "source_repository_commit": UPSTREAM_COMMIT,
        "source_engine_file": "engines/bip39_passphrase_engine.cu",
        "source_engine_sha256": source_hash,
        "engine_license": "MIT, from the pinned repository LICENSE-CODE",
        "candidate_source": "data/video-onscreen-words.json: onscreen_not_in_pool",
        "candidate_model": {
            "on_screen_floater_words": screen_words,
            "removed_previously_tested_floaters": sorted(ALREADY_TESTED_FLOATERS),
            "anchors": ["dutch@1", "fog@5", "parrot@12"],
            "required_words": ["fiber", "fork"],
            "video_order": "free words retain the 2020 written video description order",
            "post_order": "free words retain the 2020 blog post order",
            "derivation_path": "m/44'/60'/0'/0/0",
            "fog_branch_only": True,
        },
        "search_size": {
            "video_configurations_per_floater": config_count,
            "post_sets": 816,
            "fork_slots_per_post_set": 5,
            "arrangements_per_floater": per_word,
            "floaters": len(screen_words),
            "total_generated_arrangements": total,
            "expected_checksum_valid_at_one_in_sixteen": total // 16,
            "mnemonic_strings_deduplicated": False,
        },
        "execution": {
            "backend": "NVRTC compiled CUDA device code launched with CUDA driver APIs",
            "gpu": cuda.get_current_device().name.decode() if isinstance(cuda.get_current_device().name, bytes) else cuda.get_current_device().name,
            "batch_size": BATCH_SIZE,
        },
        "items": [],
    }
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def finalize_manifest(screen_words):
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    latest_by_word = {}
    if LOG_PATH.exists():
        lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines[1:], start=2):
            fields = line.split("\t")
            if len(fields) != 6:
                raise RuntimeError(f"malformed search log row at line {line_number}")
            index = int(fields[0])
            word = fields[1]
            arrangements = int(fields[2])
            valid_count = int(fields[3])
            if word not in screen_words or screen_words[index] != word:
                raise RuntimeError(f"search log row {line_number} does not match the candidate list")
            if arrangements < 0 or valid_count < 0 or valid_count > arrangements:
                raise RuntimeError(f"search log row {line_number} has invalid counts")
            latest_by_word[word] = {
                "index": index,
                "arrangements": arrangements,
                "checksum_valid": valid_count,
                "seconds": float(fields[4]),
                "result": fields[5],
            }

    completed = [row for row in latest_by_word.values() if row["result"] in {"no_match", "hit"}]
    hit_rows = [row for row in completed if row["result"] == "hit"]
    all_words_complete = len(completed) == len(screen_words)
    outcome = "hit" if hit_rows else "complete_no_match" if all_words_complete else "partial"
    manifest["outcome"] = {
        "status": outcome,
        "candidate_words_completed": len(completed),
        "candidate_words_expected": len(screen_words),
        "generated_arrangements": sum(row["arrangements"] for row in completed),
        "checksum_valid_derivations": sum(row["checksum_valid"] for row in completed),
        "hit_word_indices": [row["index"] for row in hit_rows],
        "mnemonic_strings_deduplicated": False,
    }
    if LOG_PATH.exists():
        contents = LOG_PATH.read_bytes()
        manifest["items"] = [{
            "file": LOG_PATH.name,
            "bytes": len(contents),
            "sha256": hashlib.sha256(contents).hexdigest(),
        }]
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def scan_all(module, configs, post_sets, words, screen_words, word_index,
             word_data, word_lengths, source_hash, max_words):
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    per_word = len(configs) * 816 * 5
    total_arrangements = 0
    total_valid = 0
    completed = load_completed_words()
    if not LOG_PATH.exists():
        LOG_PATH.write_text(
            "index\tword\tarrangements\tchecksum_valid\tseconds\tresult\n",
            encoding="utf-8",
        )
    anchors = [word_index[word] for word in ("dutch", "fog", "parrot", "fork")]
    screen_indices = [word_index[word] for word in screen_words]
    target = bytes.fromhex(TARGET_ADDRESS[2:])
    buffers = create_search_buffers(
        configs, post_sets, screen_indices, word_data, word_lengths, target,
    )
    todo = [(i, word) for i, word in enumerate(screen_words) if word not in completed]
    if max_words is not None:
        todo = todo[:max_words]
    print(f"searching {len(todo)} remaining screen words, {per_word:,} arrangements each", flush=True)

    for order_index, word in todo:
        screen_position = screen_words.index(word)
        start = screen_position * per_word
        finished = 0
        valid_total = 0
        begun = time.monotonic()
        last_report = begun
        hit_ordinal = None
        while finished < per_word:
            count = min(BATCH_SIZE, per_word - finished)
            found, valid_count = run_search_range(
                module, buffers, len(screen_words), start + finished, count, anchors,
            )
            valid_total += valid_count
            if found >= 0:
                hit_ordinal = start + finished + found
                break
            finished += count
            now = time.monotonic()
            if now - last_report >= 30:
                rate = valid_total / max(1.0, now - begun)
                print(
                    f"{word} {finished:,}/{per_word:,} arrangements, "
                    f"{valid_total:,} valid, {rate:,.0f} derivations/s",
                    flush=True,
                )
                last_report = now

        result = "no_match"
        if hit_ordinal is not None:
            seed_indices = make_seed_words(
                hit_ordinal, configs, post_sets, screen_indices, len(screen_words), *anchors
            )
            mnemonic = " ".join(words[index] for index in seed_indices)
            if not checksum_valid(seed_indices) or derive_cpu_address(mnemonic) != TARGET_ADDRESS:
                raise RuntimeError("GPU hit failed independent BIP39 and CPU address re-derivation")
            HIT_PATH.write_text(mnemonic + "\n", encoding="utf-8")
            result = "hit"
            print(f"confirmed target match stored in {HIT_PATH.name}", flush=True)

        elapsed = time.monotonic() - begun
        arrangement_count = finished if hit_ordinal is None else (hit_ordinal - start + 1)
        if hit_ordinal is None and arrangement_count != per_word:
            raise RuntimeError("word sweep stopped without a complete unit or confirmed hit")
        SEARCH_DIR.mkdir(parents=True, exist_ok=True)
        if not LOG_PATH.exists():
            header = "index\tword\tarrangements\tchecksum_valid\tseconds\tresult\n"
            LOG_PATH.write_text(header, encoding="utf-8")
            if BACKUP_LOG_PATH.exists():
                backup_text = BACKUP_LOG_PATH.read_text(encoding="utf-8")
                if backup_text.startswith(header):
                    LOG_PATH.write_text(backup_text, encoding="utf-8")
        with LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(
                f"{order_index}\t{word}\t{arrangement_count}\t{valid_total}\t"
                f"{elapsed:.1f}\t{result}\n"
            )
            log.flush()
        shutil.copyfile(LOG_PATH, BACKUP_LOG_PATH)
        finalize_manifest(screen_words)
        total_arrangements += arrangement_count
        total_valid += valid_total
        print(
            f"completed {word} ({order_index + 1}/{len(screen_words)}), "
            f"{arrangement_count:,} arrangements, {valid_total:,} checksum-valid, "
            f"{elapsed / 60:.1f} min, {result}",
            flush=True,
        )
        if result == "hit":
            return
    print(
        f"run segment complete: {total_arrangements:,} arrangements, "
        f"{total_valid:,} checksum-valid derivations across {len(todo)} words",
        flush=True,
    )
    finalize_manifest(screen_words)


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU search of untested on-screen mineshop words")
    parser.add_argument("--max-words", type=int, default=None,
                        help="process only this many next incomplete words, for staged validation")
    parser.add_argument("--benchmark-seconds", type=float, default=0,
                        help="run repeated kernel work on completed word 0 for this many seconds, then exit")
    args = parser.parse_args()

    cuda.select_device(0)
    words = WORDLIST_PATH.read_text(encoding="utf-8").split()
    if len(words) != 2048:
        raise RuntimeError("BIP39 English wordlist is not the canonical length")
    word_index = {word: index for index, word in enumerate(words)}
    pre, mid, screen_words, word_index, order = load_pools(words)
    configs = build_video_configs(pre, mid, word_index)
    post_sets = build_post_sets(
        json.loads(POOL_PATH.read_text(encoding="utf-8"))["post_reading_order_after_dutch"],
        order,
        word_index,
    )
    print(f"video configurations {len(configs):,}; post sets {len(post_sets):,}; screen words {len(screen_words)}", flush=True)
    source, source_hash = load_engine_source()
    ptx = compile_ptx(source)
    cuda.select_device(0)
    module = nb_driver.load_module_image_ctypes(cuda.current_context(), ptx)
    flat_words, lengths = word_bytes(words)
    selftest(module, configs, post_sets, words, word_index, flat_words, lengths, screen_words)
    write_manifest(source_hash, screen_words, len(configs))
    if args.benchmark_seconds > 0:
        per_word = len(configs) * 816 * 5
        anchors = [word_index[word] for word in ("dutch", "fog", "parrot", "fork")]
        screen_indices = [word_index[word] for word in screen_words]
        buffers = create_search_buffers(
            configs, post_sets, screen_indices, flat_words, lengths,
            bytes.fromhex(TARGET_ADDRESS[2:]),
        )
        begun = time.monotonic()
        batches = 0
        valid_total = 0
        while time.monotonic() - begun < args.benchmark_seconds:
            found, valid_count = run_search_range(
                module, buffers, len(screen_words), 0, BATCH_SIZE, anchors,
            )
            if found >= 0:
                raise RuntimeError("unexpected hit while benchmarking completed word 0")
            batches += 1
            valid_total += valid_count
        elapsed = time.monotonic() - begun
        arrangements = batches * BATCH_SIZE
        print(
            f"BENCHMARK seconds={elapsed:.3f} batches={batches} "
            f"arrangements={arrangements:,} checksum_valid={valid_total:,} "
            f"arrangements_per_second={arrangements/elapsed:,.1f} "
            f"valid_derivations_per_second={valid_total/elapsed:,.1f}",
            flush=True,
        )
        return 0
    scan_all(module, configs, post_sets, words, screen_words, word_index,
             flat_words, lengths, source_hash, args.max_words)
    return 0


if __name__ == "__main__":
    sys.exit(main())
