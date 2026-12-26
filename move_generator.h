#pragma once

#include "board.h"

constexpr uint64_t G_SQUARES = bit(G1) | bit(G8);
constexpr uint64_t A_FILE    = 0x8080808080808080ULL;
constexpr uint64_t B_FILE    = 0x4040404040404040ULL;
constexpr uint64_t G_FILE    = 0x0202020202020202ULL;
constexpr uint64_t H_FILE    = 0x0101010101010101ULL;
constexpr uint64_t RANK_1    = 0x00000000000000FFULL;
constexpr uint64_t RANK_2    = 0x000000000000FF00ULL;
constexpr uint64_t RANK_3    = 0x0000000000FF0000ULL;
constexpr uint64_t RANK_6    = 0x0000FF0000000000ULL;
constexpr uint64_t RANK_7    = 0x00FF000000000000ULL;
constexpr uint64_t RANK_8    = 0xFF00000000000000ULL;

struct Pawn_Moves {
    uint64_t single_pushes;
    uint64_t double_pushes;
    uint64_t captures_west;
    uint64_t captures_east;
};

template <Color us>
constexpr uint64_t forward(uint64_t bb) {
    return us == WHITE ? bb << 8 : bb >> 8;
}

template <Color us>
constexpr uint64_t third_rank() {
    return us == WHITE ? RANK_3 : RANK_6;
}

template <Color us>
constexpr uint64_t back_rank() {
    return us == WHITE ? RANK_1 : RANK_8;
}

template <Color us>
constexpr Pawn_Moves pawn_moves_for(uint64_t pawns, uint64_t empty, uint64_t enemies) {
    uint64_t ahead = forward<us>(pawns);
    uint64_t single_pushes = ahead & empty;
    return {
        .single_pushes = single_pushes,
        .double_pushes = forward<us>(single_pushes & third_rank<us>()) & empty,
        .captures_west = ((ahead & ~A_FILE) << 1) & enemies,
        .captures_east = ((ahead & ~H_FILE) >> 1) & enemies,
    };
}

template <Color us>
class Move_Generator {
public:
    static constexpr Color them = Color(1 - us);

    explicit Move_Generator(const Board &board) : board(board) {}

    Pawn_Moves get_pawn_moves() const;
    uint64_t get_rook_moves(Square square) const;
    uint64_t get_bishop_moves(Square square) const;
    uint64_t get_queen_moves(Square square) const;
    uint64_t get_knight_moves(Square square) const;
    uint64_t get_king_moves(Square square) const;
    uint64_t get_castling_moves() const;
    uint64_t get_enemy_attacks() const;

    const Board &board;

private:
    uint64_t own_pieces() const { return board.colors[us]; }
};
