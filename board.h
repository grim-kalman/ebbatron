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

enum Castling_Type : uint64_t {
    CASTLE_NONE = 0ULL,
    CASTLE_WHITE_KINGSIDE = 2ULL,
    CASTLE_WHITE_QUEENSIDE = 32ULL,
    CASTLE_BLACK_KINGSIDE = 144115188075855872ULL,
    CASTLE_BLACK_QUEENSIDE = 2305843009213693952ULL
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
    void reset_bitboards();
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
    void put_piece(Piece piece, int square);
    void set_bitboards(const std::string &placement);
    void populate_bitboards(const std::string &placement);
    void set_active_color(const std::string &color);
    void set_castling_rights(const std::string &castling);
    void set_en_passant_square(const std::string &en_passant);
};