#pragma once
#include <cstdint>
#include <string>
#include <immintrin.h>

inline uint64_t pext(uint64_t bb, uint64_t mask) {
    return _pext_u64(bb, mask);
}

inline uint64_t pdep(uint64_t bb, uint64_t mask) {
    return _pdep_u64(bb, mask);
}

inline uint8_t get_lsb(uint64_t bb) {
    return __builtin_ctzll(bb);
}

inline uint8_t popcount(uint64_t bb) {
    return _mm_popcnt_u64(bb);
}

inline uint8_t get_bit(uint64_t bb, uint8_t square) {
    return (bb >> square) & 1ULL;
}

void print_bitboard(const uint64_t &bb);
uint64_t string_to_position(const std::string &str);