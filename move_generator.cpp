#include "move_generator.h"
#include "lookup_tables.h"
#include "utilities.h"

Move_Generator::Move_Generator(const Board &board) : board(board) {
    // Constructor implementation
}

Pawn_Moves Move_Generator::get_pawn_moves() {
    Color us = Color(board.active_color);
    uint64_t pawns   = board.pieces[PAWN] & board.colors[us];
    uint64_t empty   = ~board.occupied();
    uint64_t enemies = board.colors[1 - us] | board.en_passant_square;
    return pawn_moves_for(pawns, empty, enemies, us);
}

uint64_t Move_Generator::get_rook_moves(const uint8_t &square) {
    return sliding_attacks[rook_offsets[square] + pext(board.occupied(), rook_masks[square])] & 
    ~board.colors[board.active_color];
}

uint64_t Move_Generator::get_bishop_moves(const uint8_t &square) {
    return sliding_attacks[bishop_offsets[square] + pext(board.occupied(), bishop_masks[square])] & 
    ~board.colors[board.active_color];
}

uint64_t Move_Generator::get_queen_moves(const uint8_t &square) {
    return get_rook_moves(square) | get_bishop_moves(square);
}

uint64_t Move_Generator::get_knight_moves(const uint8_t &square) {
    return  knight_attacks[square] & 
    ~board.colors[board.active_color];
}

uint64_t Move_Generator::get_king_moves(const uint8_t &square) {
    return  king_attacks[square] & 
    ~board.colors[board.active_color];
}

uint64_t Move_Generator::get_castling_moves() {
    uint64_t empty = ~board.occupied();
    uint64_t own_back_rank = 0xFFULL << (56 * board.active_color);
    return empty & (empty >> 1) & ((empty << 1) | G_SQUARES) & board.castling_rights & own_back_rank;
}