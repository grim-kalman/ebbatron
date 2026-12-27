#pragma once
#include <cstdint>
#include <string_view>
#include <immintrin.h>
#include "board.h"

// Pick out the bits of bb that sit under the 1s of mask, and pack them side by side at the
// bottom (see the top of move_generator.cpp for how the rook lookup uses it):
//
//   mask   = 0110 0110        bb under the mask: bits 6 5 2 1 = 0 1 0 1
//   bb     = 1011 0010
//   result = 0101 = 5
inline uint64_t pext(uint64_t bb, uint64_t mask) {
    return _pext_u64(bb, mask);
}

// 1 if square is in bb, else 0: get_bit(0x000000000000FF00, E2) = 1 (rank 2 is full).
inline uint8_t get_bit(uint64_t bb, uint8_t square) {
    return (bb >> square) & 1ULL;
}

void print_bitboard(uint64_t bb);              // prints 8 rows, rank 8 on top: 1 = in bb, . = not
Square parse_square(std::string_view name);     // "e4" -> E4 (27)