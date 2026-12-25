#pragma once

#include <bit>
#include "board.h"

constexpr uint64_t G_SQUARES = 0x0200000000000002ULL;
constexpr uint64_t A_FILE    = 0x8080808080808080ULL;
constexpr uint64_t H_FILE    = 0x0101010101010101ULL;
constexpr uint64_t RANK_3    = 0x0000000000FF0000ULL;

struct Pawn_Moves {
    uint64_t single_pushes;
    uint64_t double_pushes;
    uint64_t captures_west;
    uint64_t captures_east;
};

inline uint64_t forward(uint64_t bb, Color color) {
    return std::rotl(bb, 8 + 48 * color);
}

inline uint64_t third_rank(Color color) {
    return RANK_3 << (24 * color);
}

inline Pawn_Moves pawn_moves_for(uint64_t pawns, uint64_t empty, uint64_t enemies, Color us) {
    uint64_t single_pushes = forward(pawns, us) & empty;
    return {
        .single_pushes = single_pushes,
        .double_pushes = forward(single_pushes & third_rank(us), us) & empty,
        .captures_west = (forward(pawns & ~A_FILE, us) << 1) & enemies,
        .captures_east = (forward(pawns & ~H_FILE, us) >> 1) & enemies,
    };
}

class Move_Generator {
public:
    // Constructor
    Move_Generator(const Board &board);

    // Additional functions
    Pawn_Moves get_pawn_moves();
    uint64_t get_rook_moves(const uint8_t &square);
    uint64_t get_bishop_moves(const uint8_t &square);
    uint64_t get_queen_moves(const uint8_t &square);
    uint64_t get_knight_moves(const uint8_t &square);
    uint64_t get_king_moves(const uint8_t &square);
    uint64_t get_castling_moves();
    // Add other move generation functions here

    const Board &board;
};