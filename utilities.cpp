#include <print>
#include "utilities.h"

void print_bitboard(uint64_t bb) {
    for (int square = 63; square >= 0; square--) {
        std::print("{} ", get_bit(bb, square) ? '1' : '.');
        if (square % 8 == 0) std::print("\n");
    }
}

Square parse_square(std::string_view name) {
    int file = 'h' - name[0];
    int rank = name[1] - '1';
    return Square(rank * 8 + file);
}