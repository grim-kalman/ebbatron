#include <immintrin.h>
#include "move_generator.h"
#include "lookup_tables.h"
#include "utilities.h"

#ifndef __AVX512F__
#error "ebbatron needs AVX-512: build with -march=native on a CPU that has it"
#endif

// =============================================================================================
// Rook and bishop moves: one table lookup with pext
// =============================================================================================
//
// A rook's moves depend only on the pieces standing on its lines. Which squares matter?
// For a rook on d4 (x = a square where a piece would change the answer):
//
//     a b c d e f g h
//   8 . . . . . . . .
//   7 . . . x . . . .        The board edges (d8, d1, a4, h4) don't count: the rook reaches
//   6 . . . x . . . .        an edge square whether a piece stands there or not, and there is
//   5 . . . x . . . .        nothing behind it to block. That leaves 10 squares.
//   4 . x x R x x x .
//   3 . . . x . . . .        rook_masks[d4] is exactly these 10 squares.
//   2 . . . x . . . .
//   1 . . . . . . . .
//
// 10 squares that are each empty or full make only 2^10 = 1024 different patterns. The moves
// for every pattern were worked out once and stored in sliding_attacks. To look one up we turn
// "which of my 10 squares are full" into a row number 0..1023.
//
// pext (parallel bit extract) does that in one instruction. It looks only at the bits under the
// mask and packs them side by side into a small number. An example:
//
//     a b c d e f g h
//   8 . . . . k . . .
//   7 . . . . . . . .        d6 and f4 are on the rook's lines.
//   6 . . . p . . . .        e8 and b1 are not, so pext doesn't even look at them.
//   5 . . . . . . . .
//   4 . . . R . N . .
//   3 . . . . . . . .
//   2 . . . . . . . .
//   1 . K . . . . . .
//
//   the 10 squares in bit order:  d2 d3 g4 f4 e4 c4 b4 d5 d6 d7     (bit order counts from h1,
//   is a piece there?              0  0  0  1  0  0  0  0  1  0      so it looks jumbled)
//
//   packed, bit 9 on the left:    0100001000 = 264, so the answer is row 264 of d4's rows
//
//   sliding_attacks[ rook_offsets[d4]  +  pext(board, rook_masks[d4]) ]
//                    where d4's 1024       which of the 1024
//                    rows start            patterns we have (264)
//
// Rooks and bishops share one big table; every square owns its own block of rows in it.
// Bishops work the same way with their diagonals (bishop_masks).
//
// Before pext existed, engines found the row with "magic bitboards": multiply the masked board
// by a specially found number per square, and the top bits of the product are the row number.
// That gives the same kind of lookup but needs a multiply, a shift and a magic number per square.
// pext does it in one instruction (fast on Intel Haswell+ and AMD Zen 3+, very slow on Zen 1/2).

static inline uint64_t rook_attacks(Square square, uint64_t blockers) {
    return sliding_attacks[rook_offsets[square] + pext(blockers, rook_masks[square])];
}

static inline uint64_t bishop_attacks(Square square, uint64_t blockers) {
    return sliding_attacks[bishop_offsets[square] + pext(blockers, bishop_masks[square])];
}

// =============================================================================================
// Eight directions at once
// =============================================================================================
//
// An AVX-512 register (__m512i) is 512 bits: room for 8 bitboards side by side. Each of the 8
// gets its own direction from the compass in board.h:
//
//   direction:  0      1      2      3      4      5      6      7
//   move:      << 1   << 8   >> 1   >> 8   << 9   << 7   >> 7   >> 9
//               ←      ↑      →      ↓      ↖      ↗      ↙      ↘
//              \______ straight lines ___/ \____ diagonal lines ____/
//
// One instruction then works on all 8 directions at the same time.
//
// ---- Moving: STEP_1, STEP_2, STEP_4 ---------------------------------------------------------
//
// The CPU can rotate each of the 8 bitboards left by its own amount in one instruction
// (vprolvq), but it has no shift that goes left in some directions and right in others. A
// rotation is a shift where the bits that fall off one end come back in at the other, as if
// the 64 bits were a ring:
//
//   x << 8          the 8 bits that fall off the top are gone
//   rotate left 8   the 8 bits that fall off the top come back in at the bottom
//
// Going 56 steps left around a ring of 64 ends where going 8 steps right does, so:
//
//   >> 1 = rotate 64 - 1 = 63      >> 8 = rotate 56      >> 7 = rotate 57      >> 9 = rotate 55
//
// An example: e4 is bit 27. e4 >> 8 = bit 19 = e3. Rotating 56 instead: 27 + 56 = 83, which is
// past the end of the ring, so it comes around again: 83 - 64 = 19 = e3. The same square.
//
// STEP_1 moves every direction one square, STEP_2 two squares and STEP_4 four squares.
// Some numbers appear twice in STEP_4 because two directions land on the same rotation:
// 32 is half the ring, so << 32 and >> 32 are both rotate 32; >> 28 is rotate 36, the same as
// << 36; and >> 36 is rotate 28, the same as << 28.
//
// alignas(64) puts each set of 8 numbers on one cache line, so the CPU reads all 8 at once.

//                                                    ←    ↑    →    ↓    ↖    ↗    ↙    ↘
alignas(64) static constexpr uint64_t STEP_1[8] = {   1,   8,  63,  56,   9,   7,  57,  55};
alignas(64) static constexpr uint64_t STEP_2[8] = {   2,  16,  62,  48,  18,  14,  50,  46};
alignas(64) static constexpr uint64_t STEP_4[8] = {   4,  32,  60,  32,  36,  28,  36,  28};

// ---- Cleaning up: FENCE ---------------------------------------------------------------------
//
// Rotating leaves junk in two ways:
//   1. wrap-around: bits that fall off one end come back in at the other end
//   2. side edges:  a bit that steps off the a-file lands on the h-file one rank up
//
// A rook on a4 (bit 31) takes one step << 1 and lands on bit 32, which is h5:
//
//   before                 after rotate 1
//   5 . . . . . . . .      5 . . . . . . . X   <- h5: nonsense
//   4 R . . . . . . .      4 . . . . . . . .
//     a b c d e f g h        a b c d e f g h
//
// But moving toward the a-file you can never honestly land on the h-file: you would have come
// from beyond the board. So whatever is on the h-file after a << 1 is junk, and we wipe the
// whole h-file. Wrapped bits land there too (a8 = bit 63 rotates to bit 0 = h1), so one fence
// catches both kinds of junk. Every direction wipes the edge behind it and keeps the rest:

alignas(64) static constexpr uint64_t FENCE[8] = {
    ~H_FILE,              // direction 0  ←  << 1   never lands on the h-file
    ~RANK_1,              // direction 1  ↑  << 8   never lands on rank 1
    ~A_FILE,              // direction 2  →  >> 1   never lands on the a-file
    ~RANK_8,              // direction 3  ↓  >> 8   never lands on rank 8
    ~(H_FILE | RANK_1),   // direction 4  ↖  << 9   never lands on the h-file or rank 1
    ~(A_FILE | RANK_1),   // direction 5  ↗  << 7   never lands on the a-file or rank 1
    ~(H_FILE | RANK_8),   // direction 6  ↙  >> 7   never lands on the h-file or rank 8
    ~(A_FILE | RANK_8),   // direction 7  ↘  >> 9   never lands on the a-file or rank 8
};

// ---- Knights --------------------------------------------------------------------------------
//
// A knight also has 8 jumps, so the knights get a register of their own, and each of its 8
// bitboards makes one jump. Like the compass in board.h, look at a knight on e4 (bit 27):
//
//              c        d        e        f        g
//   rank 6     .     27 + 17     .     27 + 15     .
//   rank 5  27 + 10     .        .        .     27 + 6
//   rank 4     .        .       [N]       .        .
//   rank 3  27 - 6      .        .        .     27 - 10
//   rank 2     .     27 - 15     .     27 - 17     .
//
// So the 8 jumps are << 17, << 15, << 10, << 6, >> 6, >> 10, >> 15 and >> 17, and >> n is again
// rotate 64 - n. Each jump gets a fence the same way: jumping 2 up you can never land on
// ranks 1-2, jumping 2 toward the a-file never on the g- or h-file, and so on.

//                                                       << 17  << 15  << 10   << 6   >> 6  >> 10  >> 15  >> 17
alignas(64) static constexpr uint64_t KNIGHT_JUMP[8] = {    17,    15,    10,     6,    58,    54,    49,    47};

alignas(64) static constexpr uint64_t KNIGHT_FENCE[8] = {
    ~(H_FILE | RANK_1 | RANK_2),   // << 17   2 up,   1 toward a   never lands on the h-file or ranks 1-2
    ~(A_FILE | RANK_1 | RANK_2),   // << 15   2 up,   1 toward h   never lands on the a-file or ranks 1-2
    ~(H_FILE | G_FILE | RANK_1),   // << 10   1 up,   2 toward a   never lands on the g/h-files or rank 1
    ~(A_FILE | B_FILE | RANK_1),   // << 6    1 up,   2 toward h   never lands on the a/b-files or rank 1
    ~(H_FILE | G_FILE | RANK_8),   // >> 6    1 down, 2 toward a   never lands on the g/h-files or rank 8
    ~(A_FILE | B_FILE | RANK_8),   // >> 10   1 down, 2 toward h   never lands on the a/b-files or rank 8
    ~(H_FILE | RANK_7 | RANK_8),   // >> 15   2 down, 1 toward a   never lands on the h-file or ranks 7-8
    ~(A_FILE | RANK_7 | RANK_8),   // >> 17   2 down, 1 toward h   never lands on the a-file or ranks 7-8
};

// ---- Small helpers --------------------------------------------------------------------------
//
// The pictures show the 8 bitboards of a register, direction 0 first:
//
//   direction:  0←  1↑  2→  3↓  4↖  5↗  6↙  7↘
//
// Each helper is one or two CPU instructions with a long name. The names are built from parts,
// like LEGO:
//
//   _mm512_mask_set1_epi64
//    │      │    │    └─ the register is cut into 64-bit pieces: our 8 bitboards
//    │      │    └────── what to do: set every chosen bitboard to the same 1 value
//    │      └─────────── only in the chosen directions; the others keep what they had
//    │                   (maskz instead: the others become empty, z = zero)
//    └────────────────── works on the whole 512-bit register
//
// Some helpers also take 8 yes/no switches, one per direction (type __mmask8, see DIAGONALS
// below).
//
// static inline means there is no real function call: the compiler pastes the instruction in
// wherever the helper is used. A helper costs nothing; it only gives the instruction a name.

// Pick up 8 numbers from memory into one register, one per direction. The CPU only computes with
// numbers in registers:   load(STEP_1) = [ 1  8  63  56  9  7  57  55 ]
static inline __m512i load(const uint64_t (&values)[8]) { return _mm512_load_si512(values); }

// Some directions at once, as 8 switches: one bit per direction, 1 = chosen. Bit 0 is
// direction 0, so like every number the switches are read right to left:
//
//                              directions: 76543210
//                                          ↘↙↗↖↓→↑←
static constexpr __mmask8 DIAGONALS =     0b11110000;   // directions 4-7: ↖ ↗ ↙ ↘

// The same bitboard in all 8 directions. One instruction (vpbroadcastq) copies one 64-bit
// number 8 times:
//
//   broadcast(d6) = [ d6  d6  d6  d6  d6  d6  d6  d6 ]
//
// The same as bbs[0] = bb; bbs[1] = bb; ... bbs[7] = bb; but in one go.
static inline __m512i broadcast(uint64_t bb) { return _mm512_set1_epi64(bb); }

// The same bitboard, but only in the chosen directions; the others are empty. It is the same
// instruction as broadcast, with 8 switches that pick where the copies go:
//
//   switches (0b11000000):          0   0   0   0   0   0   1   1
//   broadcast_to(0b11000000, g5) = [ .   .   .   .   .   .   g5  g5 ]
static inline __m512i broadcast_to(__mmask8 directions, uint64_t bb) { return _mm512_maskz_set1_epi64(directions, bb); }

// The sliders, each in the directions it slides in: rooks and queens move straight, bishops and
// queens diagonally. Copy the straight ones into all 8 directions, then overwrite the diagonal
// directions (4-7) with the diagonal ones:
//
//   broadcast(s):                  [ s  s  s  s  s  s  s  s ]
//   overwrite DIAGONALS with d:    [ s  s  s  s  d  d  d  d ]   = sliders(s, d)
//
// With an enemy rook on e8, a bishop on b4 and a queen on a1: s = e8 a1 and d = b4 a1, so
// directions 0-3 hold e8 a1 and directions 4-7 hold b4 a1. The queen is in all 8.
static inline __m512i sliders(uint64_t straight, uint64_t diagonal) {
    return _mm512_mask_set1_epi64(broadcast(straight), DIAGONALS, diagonal);
}

// Rotate each direction left by its own amount:   rotate(x, STEP_1) moves direction 0 by << 1,
// direction 1 by << 8, direction 2 by >> 1, ... each its own way. A piece on e4 in all 8:
//
//   rotate(broadcast(e4), STEP_1) = [ d4  e5  f4  e3  d5  f5  d3  f3 ]
//                                     ←   ↑   →   ↓   ↖   ↗   ↙   ↘      its 8 neighbours
static inline __m512i rotate(__m512i bbs, const uint64_t (&amounts)[8]) { return _mm512_rolv_epi64(bbs, load(amounts)); }

// a | (b & c) in one instruction. In slide it reads: rays | (passable & moved rays), "keep the
// rays, and add the moved rays wherever it is passable".
//
// vpternlog can do any mix of AND, OR and NOT on 3 inputs; you choose the mix with an 8-bit
// answer table, one answer for each of the 8 ways a, b, c can be:
//
//   a b c   a | (b & c)
//   1 1 1   1   bit 7
//   1 1 0   1   bit 6
//   1 0 1   1   bit 5
//   1 0 0   1   bit 4
//   0 1 1   1   bit 3
//   0 1 0   0   bit 2
//   0 0 1   0   bit 1
//   0 0 0   0   bit 0        read top to bottom: 1111 1000 = 0xF8
//
// An example from slide, one direction: a = a1 a2 (the rays), b = a3 a4 a5 (passable),
// c = a2 a3 (the rays moved one square). b & c = a3, so a | (b & c) = a1 a2 a3.
static inline __m512i or_and(__m512i a, __m512i b, __m512i c) { return _mm512_ternarylogic_epi64(a, b, c, 0xF8); }

// ---- slide: move the rays along every direction at once -------------------------------------
//
// rays:     the squares reached so far. They start as the pieces themselves.
// blockers: the pieces that stop a ray.
// passable: where a ray may land: every square that is not a blocker, fenced per direction.
//
// passable is worked out first, in one instruction (vpandnq, "AND NOT"):
//
//   passable = NOT a blocker  AND  inside this direction's fence
//
// For direction ↓ with blockers on b6, d6, g5 and h8 (the fence of ↓ wipes rank 8):
//
//     abcdefgh
//   8 ........     the fence
//   7 11111111
//   6 1.1.1111     b6 and d6 block
//   5 111111.1     g5 blocks
//   4 11111111
//   3 11111111
//   2 11111111
//   1 11111111
//
// Instead of stepping one square at a time (7 steps), the rays jump 1, then 2, then 4 squares:
// 1 + 2 + 4 = 7, the longest line on the board. A jump may only land if every square it flies
// over is passable too, so after each jump passable is shrunk to the squares where the next,
// twice as long jump may land: passable &= passable moved.
//
// One direction, ↑: a rook on a1 sliding up the a-file, with a piece on a6. In this direction
// one square is << 8, two squares << 16 and four squares << 32:
//
//   square:        a1 a2 a3 a4 a5 a6 a7 a8
//   pieces:         R  .  .  .  .  P  .  .
//   passable:       .  1  1  1  1  .  1  1      1 = no blocker (a1 isn't: the rook is there)
//
//   jump 1:   rays |= passable & (rays moved 1 square)
//   rays:           1  1  .  .  .  .  .  .      a2 is reached
//
//   passable &= passable moved 1 square
//   passable:       .  .  1  1  1  .  .  1      1 = this square and the 1 before it are passable:
//                                               a 2-square jump may land here
//   jump 2:   rays |= passable & (rays moved 2 squares)
//   rays:           1  1  1  1  .  .  .  .      a3 and a4 are reached (from a1 and a2)
//
//   passable &= passable moved 2 squares
//   passable:       .  .  .  .  1  .  .  .      1 = this square and the 3 before it are passable:
//                                               a 4-square jump may land here
//   jump 4:   rays |= passable & (rays moved 4 squares)
//   rays:           1  1  1  1  1  .  .  .      a5 is reached (from a1)
//
// The rays stop just before P. P is not passable, so nothing lands on it, and passable is
// broken behind P, so nothing jumps over it. passable is fenced too, so junk that wraps around
// always lands where passable is 0 and is thrown away.
static inline __m512i slide(__m512i rays, uint64_t blockers) {
    __m512i passable = _mm512_andnot_si512(broadcast(blockers), load(FENCE));   // not a blocker, and inside the fence
    rays     = or_and(rays, passable, rotate(rays, STEP_1));
    passable = passable & rotate(passable, STEP_1);
    rays     = or_and(rays, passable, rotate(rays, STEP_2));
    passable = passable & rotate(passable, STEP_2);
    return or_and(rays, passable, rotate(rays, STEP_4));
}

// ---- step: the last square ------------------------------------------------------------------
//
// slide only lands on passable squares, so every ray stops just BEFORE the first piece in its
// way. But the rook attacks that piece too. One more step moves everything one square on:
//
//   square:        a1 a2 a3 a4 a5 a6 a7 a8
//   pieces:         R  .  .  .  .  P  .  .
//   after slide:    1  1  1  1  1  .  .  .
//   step:           .  1  1  1  1  1  .  .      a2-a5 are still reached (each from the square
//                                               before), a6 (the piece) is reached now, a1 (the
//                                               rook) is not
//
// This step doesn't use passable, so it fences itself.
static inline __m512i step(__m512i bbs) { return rotate(bbs, STEP_1) & load(FENCE); }

// ---- knight_jumps: all 8 knight jumps at once ------------------------------------------------
//
// Put every knight in all 8 directions, let each direction make its own jump (KNIGHT_JUMP), and
// wipe the jumps that left the board (KNIGHT_FENCE). A knight on g1:
//
//   jump:     << 17   << 15   << 10   << 6    >> 6    >> 10   >> 15   >> 17
//   lands:    f3      h3      e2      a1      e8      a7      f7      h7
//   real?     yes     yes     yes     no, it wrapped around: the fence wipes it
//
// What is left, f3, h3 and e2, is exactly where a knight on g1 can jump.
static inline __m512i knight_jumps(uint64_t knights) { return rotate(broadcast(knights), KNIGHT_JUMP) & load(KNIGHT_FENCE); }

// ---- combine: 8 bitboards into one ----------------------------------------------------------
//
// OR the 8 bitboards together into one normal bitboard. The CPU folds the register in half
// 3 times, like a sheet of paper:
//
//   8 bitboards:   0     1     2     3     4     5     6     7
//   fold 1:        0|4   1|5   2|6   3|7                            the upper half onto the lower
//   fold 2:        0|4|2|6     1|5|3|7
//   fold 3:        all 8 together, then out of the register as a normal number
//
//   combine([ c6   d7 d8   .   d5   .   .   g7   h4 ]) = c6 d5 d7 d8 g7 h4
static inline uint64_t combine(__m512i bbs) { return _mm512_reduce_or_epi64(bbs); }

// =============================================================================================

// All our pawn moves (see pawn_moves_for in move_generator.h for a worked example). The en passant
// square counts as an enemy, so a pawn may capture onto it: after black plays d7-d5 next to our
// pawn on e5, d6 is the en passant square and e5 can capture west onto it.
template <Color us>
Pawn_Moves Move_Generator<us>::get_pawn_moves() const {
    uint64_t pawns   = board.pieces[PAWN] & own_pieces();
    uint64_t empty   = ~board.occupied();
    uint64_t enemies = board.colors[them] | board.en_passant_square;
    return pawn_moves_for<us>(pawns, empty, enemies);
}

// Every square the rook can reach (one pext lookup, see the top of this file), minus the squares
// of our own pieces: we may take an enemy piece, never our own.
//
//     a b c d e f g h
//   8 . . . . k . . .        rook_attacks(d4)  = d5 d6, c4 b4 a4, e4 f4, d3 d2 d1
//   7 . . . . . . . .                            (it stops ON the first piece in each direction)
//   6 . . . p . . . .        & ~own_pieces()   = d5 d6, c4 b4 a4, e4, d3 d2 d1
//   5 . . . . . . . .                            (f4 is our knight: gone; d6 stays, a capture)
//   4 . . . R . N . .
//   3 . . . . . . . .
//   2 . . . . . . . .
//   1 . K . . . . . .
template <Color us>
uint64_t Move_Generator<us>::get_rook_moves(Square square) const {
    return rook_attacks(square, board.occupied()) & ~own_pieces();
}

// The same as the rook, along the diagonals.
template <Color us>
uint64_t Move_Generator<us>::get_bishop_moves(Square square) const {
    return bishop_attacks(square, board.occupied()) & ~own_pieces();
}

// A queen moves like a rook and a bishop together.
template <Color us>
uint64_t Move_Generator<us>::get_queen_moves(Square square) const {
    return get_rook_moves(square) | get_bishop_moves(square);
}

// A knight's jumps don't depend on other pieces, so they come straight from a table. At the start
// of the game: knight_attacks[g1] = e2 f3 h3, and e2 holds our pawn, so the moves are f3 h3.
template <Color us>
uint64_t Move_Generator<us>::get_knight_moves(Square square) const {
    return knight_attacks[square] & ~own_pieces();
}

// The same for the king. At the start of the game: king_attacks[e1] = d1 d2 e2 f2 f1, all
// holding our pieces, so no moves. (Whether a square is attacked is checked with
// get_enemy_attacks.)
template <Color us>
uint64_t Move_Generator<us>::get_king_moves(Square square) const {
    return king_attacks[square] & ~own_pieces();
}

// Castling as the square the king lands on: g1 (short) or c1 (long) for white, g8 or c8 for
// black. castling_rights already holds those squares for the castlings still allowed. The
// squares between king and rook must be empty:
//
//     a b c d e f g h
//   1 R . . . K . . R        short: f1 and g1 empty      long: b1, c1 and d1 empty
//
// Instead of a test per castling, one formula checks every target square T at once:
//
//   empty                    T itself is empty                      g1 / c1
//   empty >> 1               the square next to T, toward a, too    f1 / b1
//   (empty << 1) | G_SQUARES the square next to T, toward h, too    h1 / d1
//                            (but h1 holds the rook, so for g1 that test is skipped: G_SQUARES)
//
// (empty >> 1) has the bit of square T + 1 at bit T: shifting moves every square one step, so
// "is the neighbour empty" lands right on T. Here everything is empty, so g1 and c1 come out.
// With a knight on b1, the test "toward a" fails for c1: only g1 comes out. back_rank keeps our
// own side's squares. Whether the king passes through check is tested with get_enemy_attacks.
template <Color us>
uint64_t Move_Generator<us>::get_castling_moves() const {
    uint64_t empty = ~board.occupied();
    return empty & (empty >> 1) & ((empty << 1) | G_SQUARES) & board.castling_rights & back_rank<us>();
}

// Every square an enemy piece attacks: our king may not step onto any of them.
//
// Our king doesn't block (see-through). If a rook checks it along a rank, the squares behind
// the king are attacked too, so the king can't escape by stepping away along the same line:
//
//     a b c d e f g h
//   1 r . . . K . . .     the rook hits b1, c1, d1, the king, and f1, g1, h1:
//                         stepping to f1 would still be check
//
// 1. sliders: rooks and queens into the straight directions (0-3), bishops and queens into the
//    diagonal directions (4-7)
// 2. slide them along their lines until they hit a blocker: any piece except our king
// 3. add the king (all 8 directions) and the pawns (only their 2 capture directions). They join
//    only now, after the slide, because they may move just 1 square
// 4. one last step for everybody: the sliders reach the blocker they stopped in front of, and
//    the king and the pawns make their single step
// 5. the knights jump in their own register; then all 16 bitboards are OR-ed into one
//
// An example. We are white, the enemy is black:
//
//     a b c d e f g h
//   8 . . . . . . . k        enemy: k h8, r d6, p g5
//   7 . . . . . . . .        ours:  K d2, P b6
//   6 . P . r . . . .
//   5 . . . . . . p .        blockers: b6 d6 g5 h8 (not d2: our king)
//   4 . . . . . . . .
//   3 . . . . . . . .
//   2 . . . K . . . .
//   1 . . . . . . . .
//
//   direction   1 sliders   2 slide              3 + king, pawn   4 step
//   0 ←         d6          d6 c6                + h8             c6 b6 g8
//   1 ↑         d6          d6 d7 d8             + h8             d7 d8
//   2 →         d6          d6 e6 f6 g6 h6       + h8             e6 f6 g6 h6
//   3 ↓         d6          d6 d5 d4 d3 d2 d1    + h8             d5 d4 d3 d2 d1 h7
//   4 ↖         .           .                    + h8             .
//   5 ↗         .           .                    + h8             .
//   6 ↙         .           .                    + h8 g5          g7 f4
//   7 ↘         .           .                    + h8 g5          h4
//
//   2: ← stops in front of our pawn b6; ↓ slides right through our king d2
//   3: the black pawn g5 goes only into ↙ and ↘, its capture directions
//   4: ← now reaches b6 itself; h8 fell off the board in ↑ → ↖ ↗ ↘ and the fence wiped it
//
//   5 combine (no knights here):
//
//     a b c d e f g h
//   8 . . . x . . x k
//   7 . . . x . . x x
//   6 . x x r x x x x        x = attacked
//   5 . . . x . . p .
//   4 . . . x . x . x
//   3 . . . x . . . .
//   2 . . . x . . . .        our king is attacked: check
//   1 . . . x . . . .        d1 too, thanks to the see-through king: stepping back is no escape
template <Color us>
uint64_t Move_Generator<us>::get_enemy_attacks() const {
    uint64_t enemies  = board.colors[them];
    uint64_t blockers = enemies | (own_pieces() & ~board.pieces[KING]);   // every piece except our king
    uint64_t straight = (board.pieces[ROOK]   | board.pieces[QUEEN]) & enemies;
    uint64_t diagonal = (board.pieces[BISHOP] | board.pieces[QUEEN]) & enemies;
    uint64_t king     = board.pieces[KING]   & enemies;
    uint64_t pawns    = board.pieces[PAWN]   & enemies;
    uint64_t knights  = board.pieces[KNIGHT] & enemies;

    //                                 directions: 76543210
    //                                             ↘↙↗↖↓→↑←
    constexpr __mmask8 WHITE_PAWN_CAPTURES =     0b00110000;   // white pawns capture ↖ ↗
    constexpr __mmask8 BLACK_PAWN_CAPTURES =     0b11000000;   // black pawns capture ↙ ↘
    constexpr __mmask8 PAWN_CAPTURES = them == WHITE ? WHITE_PAWN_CAPTURES : BLACK_PAWN_CAPTURES;

    __m512i rays  = sliders(straight, diagonal);                                    // 1
    rays          = slide(rays, blockers);                                          // 2
    rays          = rays | broadcast(king) | broadcast_to(PAWN_CAPTURES, pawns);    // 3
    rays          = step(rays);                                                     // 4
    __m512i jumps = knight_jumps(knights);
    return combine(rays | jumps);                                                   // 5
}

template class Move_Generator<WHITE>;
template class Move_Generator<BLACK>;
