#pragma once
#include <cstdint>
#include <string_view>
#include <immintrin.h>
#include "board.h"

inline uint64_t pext(uint64_t bb, uint64_t mask) {
    return _pext_u64(bb, mask);
}

inline uint8_t get_bit(uint64_t bb, uint8_t square) {
    return (bb >> square) & 1ULL;
}

void print_bitboard(uint64_t bb);
Square parse_square(std::string_view name);