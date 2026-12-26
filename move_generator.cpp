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
// The pictures show the 8 bitboards of a register, direction 0 first.

// Pick up 8 numbers from memory into one register, one per direction. The CPU only computes with
// numbers in registers:   load(STEP_1) = [ 1  8  63  56  9  7  57  55 ]
static inline __m512i load(const uint64_t (&values)[8]) { return _mm512_load_si512(values); }

// The same bitboard in all 8 directions:   all_directions(x) = [ x  x  x  x  x  x  x  x ]
static inline __m512i all_directions(uint64_t bb) { return _mm512_set1_epi64(bb); }

// Replace the bitboard with bb in the directions whose bit is set in `directions` (bit 0 =
// direction 0); the others keep what `into` had:
//   replace(all_directions(s), 0b11110000, d) = [ s  s  s  s  d  d  d  d ]
static inline __m512i replace(__m512i into, __mmask8 directions, uint64_t bb) { return _mm512_mask_set1_epi64(into, directions, bb); }

// Rotate each direction left by its own amount:   rotate(x, STEP_1) moves direction 0 by << 1,
// direction 1 by << 8, direction 2 by >> 1, ... each its own way.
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
static inline __m512i or_and(__m512i a, __m512i b, __m512i c) { return _mm512_ternarylogic_epi64(a, b, c, 0xF8); }

// ---- slide: move the rays along every direction at once -------------------------------------
//
// rays:     the squares reached so far. They start as the pieces themselves.
// passable: where a ray may land. It starts as the empty squares, fenced per direction.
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
//   passable:       .  1  1  1  1  .  1  1      1 = empty (a1 isn't: the rook is there)
//
//   jump 1:   rays |= passable & (rays moved 1 square)
//   rays:           1  1  .  .  .  .  .  .      a2 is reached
//
//   passable &= passable moved 1 square
//   passable:       .  .  1  1  1  .  .  1      1 = this square and the 1 before it are empty:
//                                               a 2-square jump may land here
//   jump 2:   rays |= passable & (rays moved 2 squares)
//   rays:           1  1  1  1  .  .  .  .      a3 and a4 are reached (from a1 and a2)
//
//   passable &= passable moved 2 squares
//   passable:       .  .  .  .  1  .  .  .      1 = this square and the 3 before it are empty:
//                                               a 4-square jump may land here
//   jump 4:   rays |= passable & (rays moved 4 squares)
//   rays:           1  1  1  1  1  .  .  .      a5 is reached (from a1)
//
// The rays stop just before P. P is not passable, so nothing lands on it, and passable is
// broken behind P, so nothing jumps over it. passable is fenced too, so junk that wraps around
// always lands where passable is 0 and is thrown away.
static inline __m512i slide(__m512i rays, __m512i passable) {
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

// =============================================================================================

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

// Every square an enemy piece attacks: our king may not step onto any of them.
//
// Our king counts as empty (see-through). If a rook checks it along a rank, the squares behind
// the king are attacked too, so the king can't escape by stepping away along the same line:
//
//     a b c d e f g h
//   1 r . . . K . . .     the rook hits b1, c1, d1, the king, and f1, g1, h1:
//                         stepping to f1 would still be check
//
// 1. rooks and queens go into the straight directions (0-3), bishops and queens into the
//    diagonal directions (4-7):   [ s  s  s  s  d  d  d  d ]
// 2. slide them along their lines through the empty squares
// 3. add the king (one step in all 8 directions) and the pawns (one step in their 2 capture
//    directions), so the last step moves them too
// 4. one last step for everybody
// 5. the knights jump in their own register; then all 16 bitboards are OR-ed into one
template <Color us>
uint64_t Move_Generator<us>::get_enemy_attacks() const {
    uint64_t enemies  = board.colors[them];
    uint64_t our_king = board.pieces[KING] & own_pieces();
    uint64_t empty    = ~board.occupied() | our_king;
    uint64_t straight = (board.pieces[ROOK]   | board.pieces[QUEEN]) & enemies;
    uint64_t diagonal = (board.pieces[BISHOP] | board.pieces[QUEEN]) & enemies;
    uint64_t king     = board.pieces[KING]   & enemies;
    uint64_t pawns    = board.pieces[PAWN]   & enemies;
    uint64_t knights  = board.pieces[KNIGHT] & enemies;

    //                                 directions: 76543210
    //                                             ↘↙↗↖↓→↑←
    constexpr __mmask8 DIAGONALS           =     0b11110000;
    constexpr __mmask8 WHITE_PAWN_CAPTURES =     0b00110000;   // white pawns capture ↖ ↗
    constexpr __mmask8 BLACK_PAWN_CAPTURES =     0b11000000;   // black pawns capture ↙ ↘
    constexpr __mmask8 PAWN_CAPTURES = them == WHITE ? WHITE_PAWN_CAPTURES : BLACK_PAWN_CAPTURES;

    __m512i rays = replace(all_directions(straight), DIAGONALS, diagonal);      // 1
    rays = slide(rays, all_directions(empty) & load(FENCE));                    // 2
    rays = rays | replace(all_directions(king), PAWN_CAPTURES, king | pawns);   // 3
    rays = step(rays);                                                          // 4
    __m512i jumps = rotate(all_directions(knights), KNIGHT_JUMP) & load(KNIGHT_FENCE);
    return _mm512_reduce_or_epi64(rays | jumps);                                // 5
}

template class Move_Generator<WHITE>;
template class Move_Generator<BLACK>;
