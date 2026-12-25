#pragma once

#include <cstdint>
#include <string>
#include <string_view>

enum Piece_Type : uint8_t {
    PAWN,
    KNIGHT,
    BISHOP,
    ROOK,
    QUEEN,
    KING,
};

enum Color : uint8_t {
    WHITE,
    BLACK
};

enum Piece : uint8_t {
    W_PAWN = 0, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    NO_PIECE = 6,
    B_PAWN = 8, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
};

constexpr Piece_Type type_of(Piece piece) { return Piece_Type(piece & 7); }
constexpr Color color_of(Piece piece) { return Color(piece >> 3); }

enum Square : uint8_t {
    H1, G1, F1, E1, D1, C1, B1, A1,
    H2, G2, F2, E2, D2, C2, B2, A2,
    H3, G3, F3, E3, D3, C3, B3, A3,
    H4, G4, F4, E4, D4, C4, B4, A4,
    H5, G5, F5, E5, D5, C5, B5, A5,
    H6, G6, F6, E6, D6, C6, B6, A6,
    H7, G7, F7, E7, D7, C7, B7, A7,
    H8, G8, F8, E8, D8, C8, B8, A8,
};

constexpr uint64_t bit(Square square) { return 1ULL << square; }

enum Castling_Type : uint64_t {
    CASTLE_NONE            = 0,
    CASTLE_WHITE_KINGSIDE  = bit(G1),
    CASTLE_WHITE_QUEENSIDE = bit(C1),
    CASTLE_BLACK_KINGSIDE  = bit(G8),
    CASTLE_BLACK_QUEENSIDE = bit(C8),
};

inline constexpr std::string_view PIECE_SYMBOLS = "PNBRQK. pnbrqk";
inline constexpr std::string_view START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

class Board {
public:
    // Constructor
    Board();
    explicit Board(const std::string &fen);

    // Additional functions
    void print_board() const;
    void load_FEN(const std::string &fen);
    uint64_t occupied() const { return colors[WHITE] | colors[BLACK]; }

    // Bitboards
    uint64_t pieces[6];
    uint64_t colors[2];
    Piece piece_on[64];

    // Additional game state information
    uint8_t active_color;
    uint64_t castling_rights;
    uint64_t en_passant_square;
    uint16_t half_move_clock;
    uint16_t full_move_number;

private:
    char piece_symbol_at(int square) const;
    void put_piece(Piece piece, Square square);
    void reset_bitboards();
    void set_bitboards(const std::string &placement);
    void populate_bitboards(const std::string &placement);
    void set_active_color(const std::string &color);
    void set_castling_rights(const std::string &castling);
    void set_en_passant_square(const std::string &en_passant);
};