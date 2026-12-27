#pragma once

#include "board.h"

// Whole files and ranks as bitboards. In every rank (one byte of the number) the a-file is the
// left bit and the h-file the right bit (see board.h), so:
//
//   A_FILE = 0x8080808080808080   the top bit of every byte:    a1 a2 a3 a4 a5 a6 a7 a8
//   H_FILE = 0x0101010101010101   the bottom bit of every byte: h1 h2 h3 h4 h5 h6 h7 h8
//   RANK_1 = 0x00000000000000FF   the bottom byte:              a1 b1 c1 d1 e1 f1 g1 h1
//
// G_SQUARES (g1 and g8) is only used by castling.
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

// Where all our pawns can go, as 4 bitboards of target squares. West = toward the a-file,
// east = toward the h-file. For a white pawn on d4: single push d5, double push only from the
// 2nd rank, capture west c5, capture east e5.
struct Pawn_Moves {
    uint64_t single_pushes;
    uint64_t double_pushes;
    uint64_t captures_west;
    uint64_t captures_east;
};

// One square forward: up for white (<< 8, e2 -> e3), down for black (>> 8, e7 -> e6).
template <Color us>
constexpr uint64_t forward(uint64_t bb) {
    return us == WHITE ? bb << 8 : bb >> 8;
}

// The rank a pawn reaches with its first single push: a double push passes through it.
template <Color us>
constexpr uint64_t third_rank() {
    return us == WHITE ? RANK_3 : RANK_6;
}

// The rank the king and rooks start on.
template <Color us>
constexpr uint64_t back_rank() {
    return us == WHITE ? RANK_1 : RANK_8;
}

// All pawns at once: every shift moves every pawn, so there is no loop over the pawns.
//
// An example. White to move:
//
//     a b c d e f g h
//   8 . . . . k . . .
//   7 . . . . . . . .
//   6 . . . . . . r .        white pawns: a2 d4 e2 h5
//   5 . . . . p . . P        black: n b3, b e3, p e5, r g6
//   4 . . . P . . . .
//   3 . n . . b . . .
//   2 P . . . P . . .
//   1 . . . . K . . .
//
//   ahead          = every pawn one square forward              = a3 d5 e3 h6
//
//   single_pushes  = ahead, where it is empty                   = a3 d5 h6
//                    (e3 is taken by the bishop: the e2 pawn is stuck)
//
//   double_pushes  = the single pushes that landed on the 3rd   = a4
//                    rank (a3), one more square forward, where
//                    it is empty again
//
//   captures_west  = ahead, one more square toward a (<< 1),    = g6
//                    where an enemy stands: d5 -> c5, e3 -> d3,
//                    h6 -> g6, and only g6 holds an enemy
//
//   captures_east  = ahead, one more square toward h (>> 1),    = b3 e5
//                    where an enemy stands: a3 -> b3, d5 -> e5,
//                    e3 -> f3
//
// The edge: a pawn on the a-file has nothing to its west. a3 << 1 would wrap around to h4 on the
// other side of the board, so ahead & ~A_FILE wipes a3 first. In the same way h6 >> 1 would wrap
// to a5, so ahead & ~H_FILE wipes h6 before the east captures.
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

// Who checks our king, and which of our pieces may not leave their line. An example (the one
// worked out step by step above get_checks_and_pins in move_generator.cpp):
//
//     a b c d e f g h
//   8 . . . . r . . k        checkers     = b4         the bishop checks our king
//   7 . . . . . . . .        check_mask   = d2 c3 b4   to escape, block on d2 or c3 or take b4
//   6 . . . . . . . .        pin_straight = e2 ... e8  our knight may only move on the e-file
//   5 . . . . . . . .        pin_diagonal = (empty)
//   4 . b . . N . . .
//   3 . . . . . . . .
//   2 . . . . . . . .
//   1 q . B R K . . .
//
// check_mask is every square when nobody checks us, and no square in a double check (then only
// the king may move). With these, every legal move becomes plain ANDs:
//
//   moves = piece_moves & check_mask;
//   if (the piece is on pin_straight) moves &= pin_straight;
//   if (the piece is on pin_diagonal) moves &= pin_diagonal;
struct Checks_And_Pins {
    uint64_t checkers;       // enemy pieces giving check
    uint64_t check_mask;     // where a piece other than the king may move to
    uint64_t pin_straight;   // the lines of pieces pinned along a rank or file, pinner included
    uint64_t pin_diagonal;   // the same for diagonals
};

// The moves of one side. Move_Generator<WHITE>(board) generates white's moves and
// Move_Generator<BLACK>(board) black's; `us` is the side to move and `them` the other one.
// Every get_..._moves function answers with a bitboard of target squares.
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
    Checks_And_Pins get_checks_and_pins() const;

    const Board &board;

private:
    uint64_t own_pieces() const { return board.colors[us]; }
};
