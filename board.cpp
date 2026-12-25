#include <algorithm>
#include <cstdint>
#include <sstream>
#include <iostream>
#include "board.h"
#include "utilities.h"

Board::Board() {
    // Initialize the bitboards to the starting position
    bitboards[WHITE][PAWN] =       0b0000000000000000000000000000000000000000000000001111111100000000;
    bitboards[WHITE][KNIGHT] =     0b0000000000000000000000000000000000000000000000000000000001000010;
    bitboards[WHITE][BISHOP] =     0b0000000000000000000000000000000000000000000000000000000000100100;
    bitboards[WHITE][ROOK] =       0b0000000000000000000000000000000000000000000000000000000010000001;
    bitboards[WHITE][QUEEN] =      0b0000000000000000000000000000000000000000000000000000000000010000;
    bitboards[WHITE][KING] =       0b0000000000000000000000000000000000000000000000000000000000001000;
    bitboards[WHITE][PIECES] =     0b0000000000000000000000000000000000000000000000001111111111111111;

    bitboards[BLACK][PAWN] =        0b0000000011111111000000000000000000000000000000000000000000000000;
    bitboards[BLACK][KNIGHT] =      0b0100001000000000000000000000000000000000000000000000000000000000;
    bitboards[BLACK][BISHOP] =      0b0010010000000000000000000000000000000000000000000000000000000000;
    bitboards[BLACK][ROOK] =        0b1000000100000000000000000000000000000000000000000000000000000000;
    bitboards[BLACK][QUEEN] =       0b0001000000000000000000000000000000000000000000000000000000000000;
    bitboards[BLACK][KING] =        0b0000100000000000000000000000000000000000000000000000000000000000;
    bitboards[BLACK][PIECES] =      0b1111111111111111000000000000000000000000000000000000000000000000;

    all_pieces =                    0b1111111111111111000000000000000000000000000000001111111111111111;

    // Initialize the game state variables
    active_color =      0;      // White to move first
    castling_rights = CASTLE_WHITE_KINGSIDE | CASTLE_WHITE_QUEENSIDE | CASTLE_BLACK_KINGSIDE | CASTLE_BLACK_QUEENSIDE;
    en_passant_square = 0;     // 0 for "no en passant"
    half_move_clock =   0;      // No half-moves made yet (used for the fifty-move rule)
    full_move_number =  1;      // No full-moves made yet
}

Board::Board(const std::string &fen) {
    load_FEN(fen);
}

void Board::print_board() const {
    for (size_t square = 0; square < BOARD_SIZE; square++) {
        bool found_piece = false;

        for (Color color : {WHITE, BLACK}) {
            for (Piece_Type piece_type : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING}) {
                uint64_t mask = 1ULL << (63 - square);
                if (bitboards[color][piece_type] & mask) {
                    std::cout << PIECE_SYMBOLS[color * 6 + piece_type] << ' ';
                    found_piece = true;
                    break;
                }
            }
            if (found_piece) break;
        }

        if (!found_piece) {
            std::cout << ". ";
        }

        if ((square & 7) == 7) {
            std::cout << std::endl;
        }
    }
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
    update_bitboards();
}

void Board::populate_bitboards(const std::string &placement) {
    int square = 63;
    for (char c : placement) {
        if (c == '/') continue;

        if (c >= '1' && c <= '8') {
            int empty_squares = c - '0';
            square -= empty_squares;
        } else {
            size_t index = PIECE_SYMBOLS.find(c);
            Color color = Color(index / 6);
            Piece_Type type = Piece_Type(index % 6);
            bitboards[color][type] |= 1ULL << square;
            square--;
        }
    }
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
    for (auto &bb : bitboards) {
        std::fill(std::begin(bb), std::end(bb), 0);
    }
}

void Board::update_bitboards() {
        for (Piece_Type piece_type : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING}) {
            bitboards[WHITE][PIECES] |= bitboards[WHITE][piece_type];
            bitboards[BLACK][PIECES] |= bitboards[BLACK][piece_type];
        }
        all_pieces = bitboards[WHITE][PIECES] | bitboards[BLACK][PIECES];
}