#include <algorithm>
#include <cstdint>
#include <sstream>
#include <print>
#include "board.h"
#include "utilities.h"

Board::Board() : Board(std::string(START_FEN)) {}

Board::Board(const std::string &fen) {
    load_FEN(fen);
}

void Board::print_board() const {
    for (int square = 63; square >= 0; square--) {
        std::print("{} ", piece_symbol_at(square));
        if (square % 8 == 0) std::print("\n");
    }
}

char Board::piece_symbol_at(int square) const {
    return PIECE_SYMBOLS[piece_on[square]];
}

void Board::load_FEN(const std::string &fen) {
    std::string placement;
    std::string color      = "w";
    std::string castling   = "-";
    std::string en_passant = "-";
    half_move_clock  = 0;
    full_move_number = 1;

    std::istringstream fields(fen);
    fields >> placement >> color >> castling >> en_passant >> half_move_clock >> full_move_number;

    set_bitboards(placement);
    set_active_color(color);
    set_castling_rights(castling);
    set_en_passant_square(en_passant);
}

void Board::set_bitboards(const std::string &placement) {
    reset_bitboards();
    populate_bitboards(placement);
}

void Board::populate_bitboards(const std::string &placement) {
    int square = 63;
    for (char c : placement) {
        if (c == '/') continue;

        if (c >= '1' && c <= '8') {
            int empty_squares = c - '0';
            square -= empty_squares;
        } else {
            put_piece(Piece(PIECE_SYMBOLS.find(c)), square);
            square--;
        }
    }
}

void Board::put_piece(Piece piece, int square) {
    uint64_t bit = 1ULL << square;
    pieces[type_of(piece)] |= bit;
    colors[color_of(piece)] |= bit;
    piece_on[square] = piece;
}

void Board::set_active_color(const std::string &color) {
    active_color = (color == "w") ? WHITE : BLACK;
}

void Board::set_castling_rights(const std::string &castling) {
    castling_rights = CASTLE_NONE;
    for (char c : castling) {
        if (c == 'K') castling_rights |= CASTLE_WHITE_KINGSIDE;
        if (c == 'Q') castling_rights |= CASTLE_WHITE_QUEENSIDE;
        if (c == 'k') castling_rights |= CASTLE_BLACK_KINGSIDE;
        if (c == 'q') castling_rights |= CASTLE_BLACK_QUEENSIDE;
    }
}

void Board::set_en_passant_square(const std::string &en_passant) {
    en_passant_square = (en_passant == "-") ? 0 : string_to_position(en_passant);
}

void Board::reset_bitboards() {
    std::fill(std::begin(pieces), std::end(pieces), 0);
    std::fill(std::begin(colors), std::end(colors), 0);
    std::fill(std::begin(piece_on), std::end(piece_on), NO_PIECE);
}