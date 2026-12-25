#include <iostream>
#include "utilities.h"

void print_bitboard(const uint64_t &bb) {
    for (int rank = 7; rank >= 0; --rank) {
        for (int file = 7; file >= 0; --file) {
            uint64_t square_mask = 1ULL << (rank * 8 + file);
            if (bb & square_mask) {
                std::cout << "1 ";
            } else {
                std::cout << ". ";
            }
        }
        std::cout << std::endl;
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