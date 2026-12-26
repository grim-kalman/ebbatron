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

// ---- The board layout -----------------------------------------------------------------------
//
// A bitboard is one 64-bit number. A chess board has 64 squares, so every bit can stand for one
// square: 1 = "something is here", 0 = "nothing". Here is a bitboard written out flat, bit 63
// on the left and bit 0 on the right. This one, 0x000000000000FF00, holds white's pawns at the
// start of the game:
//
//   bit 63                                                              bit 0
//     ↓                                                                     ↓
//     00000000 00000000 00000000 00000000 00000000 00000000 11111111 00000000
//     \rank 8/ \rank 7/ \rank 6/ \rank 5/ \rank 4/ \rank 3/ \rank 2/ \rank 1/
//     a......h a......h a......h a......h a......h a......h a......h a......h
//
// Every group of 8 bits is one rank, and inside a group the left bit is the a-file and the
// right bit the h-file. Cut the row into its 8 groups and stack them, rank 8 on top: that's
// the board, with the columns reading a b c ... h. The pawns are the 1s on rank 2:
//
//            a b c d e f g h
//   rank 8   0 0 0 0 0 0 0 0      bits 63 .. 56
//   rank 7   0 0 0 0 0 0 0 0      bits 55 .. 48
//   rank 6   0 0 0 0 0 0 0 0      bits 47 .. 40
//   rank 5   0 0 0 0 0 0 0 0      bits 39 .. 32
//   rank 4   0 0 0 0 0 0 0 0      bits 31 .. 24
//   rank 3   0 0 0 0 0 0 0 0      bits 23 .. 16
//   rank 2   1 1 1 1 1 1 1 1      bits 15 .. 8
//   rank 1   0 0 0 0 0 0 0 0      bits  7 .. 0
//
// Every square's bit number. h1 is bit 0 and a8 is bit 63, so a rank counts up from h to a:
//
//            a  b  c  d  e  f  g  h
//   rank 8  63 62 61 60 59 58 57 56
//   rank 7  55 54 53 52 51 50 49 48
//   rank 6  47 46 45 44 43 42 41 40
//   rank 5  39 38 37 36 35 34 33 32
//   rank 4  31 30 29 28 27 26 25 24
//   rank 3  23 22 21 20 19 18 17 16
//   rank 2  15 14 13 12 11 10  9  8
//   rank 1   7  6  5  4  3  2  1  0
//
// square = (rank - 1) * 8 + file, with files counted from h (h = 0, g = 1, ... a = 7):
//   e4 = (4 - 1) * 8 + 3 = 27
//
// ---- The shifting compass -------------------------------------------------------------------
//
// Look at e4 (bit 27) and its 8 neighbours. Every neighbour is 27 plus or minus a fixed number:
//
//              d          e          f
//   rank 5    36         35         34
//           27 + 9     27 + 8     27 + 7
//
//   rank 4    28        [27]        26
//           27 + 1                27 - 1
//
//   rank 3    20         19         18
//           27 - 7     27 - 8     27 - 9
//
// One rank up is + 8, one rank down is - 8, one file toward a is + 1 and one file toward h is
// - 1. The diagonals add two of them up: up and toward a is 8 + 1 = 9.
//
// << n moves every 1 in the number from bit i to bit i + n, and >> n moves it to bit i - n.
// So one shift moves every piece on a bitboard one square in the same direction:
//
//                 << 9        << 8        << 7
//                    ↖          ↑          ↗
//
//          << 1  ←           square           →  >> 1
//
//                    ↙          ↓          ↘
//                 >> 7        >> 8        >> 9
//
// Up and down fall off the board by themselves: << 8 from rank 8 is gone. Sideways does not:
// << 1 from a4 (bit 31) lands on bit 32, which is h5, one rank up on the other side. So wipe
// the edge you would cross before shifting sideways (bb & ~A_FILE before << 1), or the one
// you would land on after it.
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
    Board();
    explicit Board(const std::string &fen);

    void print_board() const;
    void load_FEN(const std::string &fen);
    uint64_t occupied() const { return colors[WHITE] | colors[BLACK]; }

    uint64_t pieces[6];
    uint64_t colors[2];
    Piece piece_on[64];

    Color active_color;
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