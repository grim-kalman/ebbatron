#include <print>
#include "board.h"
#include "move_generator.h"
#include "utilities.h"

void print_labeled(const char *label, uint64_t bb) {
    std::println("{}", label);
    print_bitboard(bb);
    std::println("");
}

int main() {
    // Initialize Board from FEN string
    std::string fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    Board board(fen);
    Move_Generator gen(board);

    Pawn_Moves pawn_moves = gen.get_pawn_moves();
    print_labeled("Single pushes:", pawn_moves.single_pushes);
    print_labeled("Double pushes:", pawn_moves.double_pushes);
    print_labeled("Captures west:", pawn_moves.captures_west);
    print_labeled("Captures east:", pawn_moves.captures_east);

    return 0;
}