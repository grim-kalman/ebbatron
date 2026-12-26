#include "move_generator.h"
#include "lookup_tables.h"
#include "utilities.h"

static inline uint64_t rook_attacks(Square square, uint64_t blockers) {
    return sliding_attacks[rook_offsets[square] + pext(blockers, rook_masks[square])];
}

static inline uint64_t bishop_attacks(Square square, uint64_t blockers) {
    return sliding_attacks[bishop_offsets[square] + pext(blockers, bishop_masks[square])];
}

template <Color us>
Pawn_Moves Move_Generator<us>::get_pawn_moves() const {
    uint64_t pawns   = board.pieces[PAWN] & own_pieces();
    uint64_t empty   = ~board.occupied();
    uint64_t enemies = board.colors[them] | board.en_passant_square;
    return pawn_moves_for<us>(pawns, empty, enemies);
}

template <Color us>
uint64_t Move_Generator<us>::get_rook_moves(Square square) const {
    return rook_attacks(square, board.occupied()) & ~own_pieces();
}

template <Color us>
uint64_t Move_Generator<us>::get_bishop_moves(Square square) const {
    return bishop_attacks(square, board.occupied()) & ~own_pieces();
}

template <Color us>
uint64_t Move_Generator<us>::get_queen_moves(Square square) const {
    return get_rook_moves(square) | get_bishop_moves(square);
}

template <Color us>
uint64_t Move_Generator<us>::get_knight_moves(Square square) const {
    return knight_attacks[square] & ~own_pieces();
}

template <Color us>
uint64_t Move_Generator<us>::get_king_moves(Square square) const {
    return king_attacks[square] & ~own_pieces();
}

template <Color us>
uint64_t Move_Generator<us>::get_castling_moves() const {
    uint64_t empty = ~board.occupied();
    return empty & (empty >> 1) & ((empty << 1) | G_SQUARES) & board.castling_rights & back_rank<us>();
}

template class Move_Generator<WHITE>;
template class Move_Generator<BLACK>;
