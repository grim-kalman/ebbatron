#include "move_generator.h"
#include "lookup_tables.h"
#include "utilities.h"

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
// holding our pieces, so no moves. (Whether a square is attacked is a separate
// question: is_attacked.)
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
// own side's squares. This only looks at empty squares and castling rights. Castling out
// of check or past an attacked square is not caught here: that is a question for can_castle_to.
template <Color us>
uint64_t Move_Generator<us>::get_castling_moves() const {
    uint64_t empty = ~board.occupied();
    return empty & (empty >> 1) & ((empty << 1) | G_SQUARES) & board.castling_rights & back_rank<us>();
}

// Can the enemy take a piece of ours on this square?
//
// Instead of asking every enemy piece "can you reach this square?", we stand on the square and
// look outward. Moves work both ways: if a knight on f1 can jump to d2, a knight on d2 can jump
// to f1. So for each kind of piece we ask:
//
//   if OUR knight stood here, could it take an enemy knight?    then that knight can take us
//   if OUR bishop stood here, could it take an enemy bishop?    then that bishop can take us
//   ... and the same for rook, queen, king and pawn. One yes is enough.
//
// The get_..._moves functions never land on our own pieces, so a knight found that way is always
// an enemy knight. pawn_attacks is a plain table that doesn't know whose piece stands where, so
// that line also needs & colors[them].
//
// An example. We are white. Is f1 attacked? (May the king castle past it?)
//
//     a b c d e f g h
//   8 . . . . k . . .        from f1    can reach              takes
//   7 . . . . . . . .        knight     d2 e3 g3 h2            -
//   6 . . . . . . . .        bishop     e2 d3 c4, g2 h3        c4: an enemy bishop
//   5 . . . . . . . .        rook       f2 ... f8, g1          -
//   4 . . b . . . . .        queen      the last two together  - (c4 is not a queen)
//   3 . . . . . . . .        king       e2 f2 g2 g1            -
//   2 . . . . . . . .        pawn       e2 g2                  -
//   1 . . . . K . . R
//
// The bishop line found something, so f1 is attacked. For e1 every line comes up empty.
//
// Pawns are the only piece that doesn't move the same way in both directions, but it still works:
// our pawn on f1 would capture upward, onto e2 and g2, and exactly from e2 and g2 a black pawn
// captures downward onto f1. That is why the table is asked for our color.
template <Color us>
bool Move_Generator<us>::is_attacked(Square square) const {
    return (get_knight_moves(square) & board.pieces[KNIGHT]) |
           (get_bishop_moves(square) & board.pieces[BISHOP]) |
           (get_rook_moves(square)   & board.pieces[ROOK])   |
           (get_queen_moves(square)  & board.pieces[QUEEN])  |
           (get_king_moves(square)   & board.pieces[KING])   |
           (pawn_attacks[us][square] & board.pieces[PAWN] & board.colors[them]);
}

// May the king castle to this square? `target` is one of the squares from get_castling_moves, so
// the castling right is there and the squares between king and rook are empty. What is left is
// the enemy. The king may not castle out of check, past an attacked square, or into check:
//
//     a b c d e f g h
//   8 . . . . k . . .        short, target g1:
//   7 . . . . . . . .          king    e1   not attacked
//   6 . . . . . . . .          passed  f1   attacked by the bishop on c4    -> no
//   5 . . . . . . . .
//   4 . . b . . . . .        long, target c1:
//   3 . . . . . . . .          king    e1   not attacked
//   2 . . . . . . . .          passed  d1   not attacked                    -> yes
//   1 R . . . K . . R
//
// The passed square lies halfway between king and target, so it is their average:
//
//   short   (e1 + g1) / 2 = (3 + 1) / 2 = 2 = f1
//   long    (e1 + c1) / 2 = (3 + 5) / 2 = 4 = d1
//
// The target itself is not checked here. Castling into check is like any other move that leaves
// the king attacked: the enemy takes the king on the next move. That trick can't catch the other
// two squares, because by then the king has already left them.
//
// On long castling the rook also passes b1. An attacked b1 is fine: only the king's squares count.
template <Color us>
bool Move_Generator<us>::can_castle_to(Square target) const {
    Square king   = us == WHITE ? E1 : E8;
    Square passed = Square((king + target) / 2);
    return !is_attacked(king) && !is_attacked(passed);
}

template class Move_Generator<WHITE>;
template class Move_Generator<BLACK>;
