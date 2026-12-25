#include <iostream>
#include "utilities.h"

void print_bitboard(uint64_t bb) {
    for (int square = 63; square >= 0; square--) {
        std::cout << (get_bit(bb, square) ? '1' : '.') << ' ';
        if (square % 8 == 0) std::cout << '\n';
    }
}

uint64_t string_to_position(const std::string &str) {
    char file = str[0];
    char rank = str[1];
    int file_index = 'h' - file;
    int rank_index = rank - '1';
    int square = rank_index * 8 + file_index;
    return 1ULL << square;
}