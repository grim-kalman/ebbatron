#include "move_generator.h"
#include "lookup_tables.h"
#include "utilities.h"

template <Color us>
Pawn_Moves Move_Generator<us>::get_pawn_moves() const {
    uint64_t pawns   = board.pieces[PAWN] & board.colors[us];
    uint64_t empty   = ~board.occupied();
    uint64_t enemies = board.colors[them] | board.en_passant_square;
    return pawn_moves_for<us>(pawns, empty, enemies);
}

template <Color us>
uint64_t Move_Generator<us>::get_rook_moves(uint8_t square) const {
    return sliding_attacks[rook_offsets[square] + pext(board.occupied(), rook_masks[square])] & 
    ~board.colors[us];
}

template <Color us>
uint64_t Move_Generator<us>::get_bishop_moves(uint8_t square) const {
    return sliding_attacks[bishop_offsets[square] + pext(board.occupied(), bishop_masks[square])] & 
    ~board.colors[us];
}

template <Color us>
uint64_t Move_Generator<us>::get_queen_moves(uint8_t square) const {
    return get_rook_moves(square) | get_bishop_moves(square);
}

template <Color us>
uint64_t Move_Generator<us>::get_knight_moves(uint8_t square) const {
    return  knight_attacks[square] & 
    ~board.colors[us];
}

template <Color us>
uint64_t Move_Generator<us>::get_king_moves(uint8_t square) const {
    return  king_attacks[square] & 
    ~board.colors[us];
}

template <Color us>
uint64_t Move_Generator<us>::get_castling_moves() const {
    uint64_t empty = ~board.occupied();
    return empty & (empty >> 1) & ((empty << 1) | G_SQUARES) & board.castling_rights & back_rank<us>();
}

template class Move_Generator<WHITE>;
template class Move_Generator<BLACK>;
