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
//   8 . . . . . . . .
//   7 . . . x . . . .        The board edges (d8, d1, a4, h4) don't count: the rook reaches
//   6 . . . x . . . .        an edge square whether a piece stands there or not, and there is
//   5 . . . x . . . .        nothing behind it to block. That leaves 10 squares.
//   4 . x x R x x x .
//   3 . . . x . . . .        rook_masks[d4] is exactly these 10 squares.
//   2 . . . x . . . .
//   1 . . . . . . . .
//     a b c d e f g h
//
// 10 squares that are each empty or full make only 2^10 = 1024 different patterns. The moves
// for every pattern were worked out once and stored in sliding_attacks. To look one up we turn
// "which of my 10 squares are full" into a row number 0..1023.
//
// pext (parallel bit extract) does that in one instruction. It picks the bits of the board that
// sit under the 1s of the mask and packs them side by side at the bottom:
//
//   board:  1 0 1 1 0 0 1 0 1 1 0 1      (a short piece of the 64 bits)
//   mask:   0 0 1 1 0 1 1 0 0 1 0 0
//               ↓ ↓   ↓ ↓     ↓
//   pext:                 1 1 0 1 1      the bits under the mask, packed: the row number
//
//   sliding_attacks[ rook_offsets[d4]  +  pext(board, rook_masks[d4]) ]
//                    where d4's 1024       which of the 1024
//                    rows start            patterns we have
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
// An AVX-512 register (__m512i) is 512 bits: room for 8 bitboards side by side. Each one is a
// lane, and every lane gets its own direction from the compass in board.h:
//
//   lane:   0      1      2      3      4      5      6      7
//   move:  << 1   << 8   >> 1   >> 8   << 9   << 7   >> 7   >> 9
//           ←      ↑      →      ↓      ↖      ↗      ↙      ↘
//          \_______ rook lines ______/ \_____ bishop lines _____/
//
// One instruction then works on all 8 directions at the same time.
//
// ---- Moving: STEP_1, STEP_2, STEP_4 ---------------------------------------------------------
//
// The CPU can rotate every lane left by its own amount in one instruction (vprolvq), but it
// has no shift that goes left in some lanes and right in others. A rotation is a shift where
// the bits that fall off one end come back in at the other, as if the 64 bits were a ring:
//
//   x << 8          the 8 bits that fall off the top are gone
//   rotate left 8   the 8 bits that fall off the top come back in at the bottom
//
// Going 56 steps left around a ring of 64 ends where going 8 steps right does, so:
//
//   >> 1 = rotate 64 - 1 = 63      >> 8 = rotate 56      >> 7 = rotate 57      >> 9 = rotate 55
//
// STEP_1 moves every lane one square, STEP_2 two squares and STEP_4 four squares.
// 32 is half the ring, so << 32 and >> 32 are the same rotation: that's why 32 appears twice.
//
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
// catches both kinds of junk. Every lane wipes the edge behind its direction:
//
//   ←  never lands on the h-file        ↖  never on the h-file or rank 1
//   ↑  never lands on rank 1            ↗  never on the a-file or rank 1
//   →  never lands on the a-file        ↙  never on the h-file or rank 8
//   ↓  never lands on rank 8            ↘  never on the a-file or rank 8
//
// FENCE keeps every square except that edge. alignas(64) puts each set of 8 numbers on one
// cache line, so the CPU reads all 8 at once.

//                                                   ←        ↑        →        ↓        ↖        ↗        ↙        ↘
alignas(64) static constexpr uint64_t STEP_1[8] = { 1,       8,      63,      56,       9,       7,      57,      55};
alignas(64) static constexpr uint64_t STEP_2[8] = { 2,      16,      62,      48,      18,      14,      50,      46};
alignas(64) static constexpr uint64_t STEP_4[8] = { 4,      32,      60,      32,      36,      28,      36,      28};
alignas(64) static constexpr uint64_t FENCE[8]  = {~H_FILE, ~RANK_1, ~A_FILE, ~RANK_8,
                                                   ~(H_FILE | RANK_1), ~(A_FILE | RANK_1),
                                                   ~(H_FILE | RANK_8), ~(A_FILE | RANK_8)};

// ---- Knights --------------------------------------------------------------------------------
//
// A knight also has 8 jumps, so the knights get a register of their own: every lane makes one
// jump, and its fence wipes the edges that jump can never land on.
//
//            << 17         << 15            << 17: 2 up, 1 toward a     >> 17: 2 down, 1 toward h
//   << 10      .     .     .     << 6       << 15: 2 up, 1 toward h     >> 15: 2 down, 1 toward a
//              .     N     .                << 10: 1 up, 2 toward a     >> 10: 1 down, 2 toward h
//   >> 6       .     .     .     >> 10      << 6:  1 up, 2 toward h     >> 6:  1 down, 2 toward a
//            >> 15         >> 17
//
// Jumping 2 up you can never land on ranks 1-2; jumping 2 toward a, never on the g- or h-file.

//                                                       << 17  << 15  << 10  << 6   >> 6   >> 10  >> 15  >> 17
alignas(64) static constexpr uint64_t KNIGHT_JUMP[8]  = {17,    15,    10,    6,     58,    54,    49,    47};
alignas(64) static constexpr uint64_t KNIGHT_FENCE[8] = {~(H_FILE | RANK_1 | RANK_2), ~(A_FILE | RANK_1 | RANK_2),
                                                         ~(H_FILE | G_FILE | RANK_1), ~(A_FILE | B_FILE | RANK_1),
                                                         ~(H_FILE | G_FILE | RANK_8), ~(A_FILE | B_FILE | RANK_8),
                                                         ~(H_FILE | RANK_7 | RANK_8), ~(A_FILE | RANK_7 | RANK_8)};

// ---- Small helpers --------------------------------------------------------------------------

// Pick up 8 numbers from memory into one register, one per lane. The CPU only computes with
// numbers in registers.
static inline __m512i load(const uint64_t (&values)[8]) { return _mm512_load_si512(values); }

// The same bitboard in all 8 lanes.
static inline __m512i everywhere(uint64_t bb) { return _mm512_set1_epi64(bb); }

// bb in the lanes whose bit is set in `lanes` (bit 0 = lane 0), `into` in the others.
static inline __m512i put(__m512i into, __mmask8 lanes, uint64_t bb) { return _mm512_mask_set1_epi64(into, lanes, bb); }

// Rotate every lane left by its own amount.
static inline __m512i rotate(__m512i bbs, const uint64_t (&amounts)[8]) { return _mm512_rolv_epi64(bbs, load(amounts)); }

// a | (b & c) in one instruction. vpternlog can do any mix of AND, OR and NOT on 3 inputs; you
// choose the mix with an 8-bit answer table, one answer for each of the 8 ways a, b, c can be:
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

// ---- spread: shine a beam down every lane at once -------------------------------------------
//
// beam: the squares lit so far. It starts as the pieces themselves.
// road: the squares a beam may light: the empty squares, fenced per lane.
//
// Instead of stepping one square at a time (7 steps), the beam jumps 1, then 2, then 4 squares:
// 1 + 2 + 4 = 7, the longest line on the board. A jump may only land if every square it crosses
// is road, so after each jump the road learns to look twice as far back: road &= road moved.
//
// One lane, a rook on square 1 shining up its file, with a piece on square 6:
//
//   square:         1  2  3  4  5  6  7  8
//   pieces:         R  .  .  .  .  P  .  .
//   road:           .  1  1  1  1  .  1  1      1 = empty: the beam may light it
//
//   jump 1:   beam |= road & (beam moved 1)
//   beam:           1  1  .  .  .  .  .  .      square 2 lights up
//   road &= road moved 1                        road now means "2 empty squares in a row end here"
//   road:           .  .  1  1  1  .  .  1
//
//   jump 2:   beam |= road & (beam moved 2)
//   beam:           1  1  1  1  .  .  .  .      squares 3 and 4 light up (from 1 and 2)
//   road &= road moved 2                        road now means "4 empty squares in a row end here"
//   road:           .  .  .  .  1  .  .  .
//
//   jump 4:   beam |= road & (beam moved 4)
//   beam:           1  1  1  1  1  .  .  .      square 5 lights up (from 1)
//
// The beam stops just before P. P is not road, so nothing lands on it, and the road behind P
// is broken, so nothing jumps over it. The road is fenced too, so junk that wraps around always
// lands where the road is 0 and is thrown away.
static inline __m512i spread(__m512i beam, __m512i road) {
    beam = or_and(beam, road, rotate(beam, STEP_1));
    road = road & rotate(road, STEP_1);
    beam = or_and(beam, road, rotate(beam, STEP_2));
    road = road & rotate(road, STEP_2);
    return or_and(beam, road, rotate(beam, STEP_4));
}

// ---- one_step: the last square --------------------------------------------------------------
//
// spread only lights empty squares, so every beam stops just BEFORE the first piece in its way.
// But the rook attacks that piece too. One more step moves everything one square on:
//
//   square:         1  2  3  4  5  6  7  8
//   after spread:   1  1  1  1  1  .  .  .
//   one step:       .  1  1  1  1  1  .  .      2-5 stay lit (each one from the square before),
//                                               6 (the piece) is lit now, 1 (the rook) is not
//
// This step doesn't use the road, so it fences itself.
static inline __m512i one_step(__m512i bbs) { return rotate(bbs, STEP_1) & load(FENCE); }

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
//   1 r . . . K . . .     the rook hits b1, c1, d1, the king, and f1, g1, h1:
//     a b c d e f g h     stepping to f1 would still be check
//
// 1. rooks and queens go into the rook lanes (0-3), bishops and queens into the bishop lanes (4-7)
// 2. spread them along their lines through the empty squares
// 3. drop in the king (one step in all 8 directions) and the pawns (one step in their 2 capture
//    directions: ↖ ↗ for white, ↙ ↘ for black), so the last step moves them too
// 4. one last step for everybody
// 5. the knights jump in their own register; then everything is OR-ed into one bitboard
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

    //                           lanes: 76543210
    constexpr __mmask8 BISHOP_LANES = 0b11110000;
    constexpr __mmask8 PAWN_LANES   = them == WHITE ? 0b00110000 : 0b11000000;

    __m512i beams = put(everywhere(straight), BISHOP_LANES, diagonal);    // 1
    beams = spread(beams, everywhere(empty) & load(FENCE));                // 2
    beams = beams | put(everywhere(king), PAWN_LANES, king | pawns);       // 3
    beams = one_step(beams);                                               // 4
    __m512i jumps = rotate(everywhere(knights), KNIGHT_JUMP) & load(KNIGHT_FENCE);
    return _mm512_reduce_or_epi64(beams | jumps);                          // 5
}

template class Move_Generator<WHITE>;
template class Move_Generator<BLACK>;
