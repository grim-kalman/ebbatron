#include <print>
#include "board.h"
#include "move_generator.h"
#include "utilities.h"

int main() {
    // Initialize Board from FEN string
    std::string fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    Board board(fen);
    Move_Generator gen(board);

    // Generate pawn moves for each square and print them
    for (int i = 0; i < 64; i++) {
        uint64_t moves = gen.get_pawn_moves(i);
        std::println("Pawn moves for square {}:", i);
        print_bitboard(moves);
        std::println("");
    }

    return 0;
}