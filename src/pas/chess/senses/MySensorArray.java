package src.pas.chess.senses;


// SYSTEM IMPORTS
import edu.bu.jmat.Matrix;

import edu.bu.pas.chess.Action;
import edu.bu.pas.chess.GameView;
import edu.bu.pas.chess.GenericGame;
import edu.bu.pas.chess.trees.evaluators.senses.SensorArray;
import edu.bu.pas.chess.BoardView;
import edu.bu.pas.chess.enums.Color;
import edu.bu.pas.chess.enums.Piece;
import edu.bu.pas.chess.utils.Coordinate;

import java.util.Arrays;
import java.util.List;
import java.util.ArrayList;

// JAVA PROJECT IMPORTS


/**
 * A suite of sensors to convert a {@link GameView} into a feature vector (must be a row-vector).
 */
public class MySensorArray extends SensorArray
{
    //how my inputs are laid out - help from mahir
    //0-17- the original 18 summary featurse, rescaled so they all use about the same -1..1 range
    //18-785-the board, 1 if that piece is on that square (white pawn..king then black pawn..king, 64 squares each)
    //786-913-cheapest attacker of every square for white then black, 0 means nothing hits it
    //914-957-extra hand made features, white's value then black's
    private static final int BASE = 18;
    private static final int BOARD_START = BASE;
    private static final int ATTACK_START = BOARD_START + 2 * 6 * 64;
    private static final int EXTRA_START = ATTACK_START + 2 * 64;
    private static final int NUM_EXTRA = 44;

    //false leave the extra hand made features out (backup model in cas one of them is wrong)
    private static final boolean USE_EXTRA = true;


    public static final int NUM_FEATURES = EXTRA_START + (USE_EXTRA ? NUM_EXTRA : 0);

    //white is index 0 and black is index 1 in every array below
    private static final Color[] COLORS = {Color.WHITE, Color.BLACK};

    //max non-king material for one side: 8 pawns + 2 knights + 2 bishops + 2 rooks + 1 queen = 39
    private static final double MAX_MATERIAL = 39.0;



    //piec square tables from white's view, row 0 is rank 8 and row 7 is rank 1
    private static final int[] PAWN_PST = {
            0,  0,  0,  0,  0,  0,  0,  0,
            50, 50, 50, 50, 50, 50, 50, 50,
            10, 10, 20, 30, 30, 20, 10, 10,
            5,  5, 10, 25, 25, 10,  5,  5,
            0,  0,  0, 20, 20,  0,  0,  0,
            5, -5,-10,  0,  0,-10, -5,  5,
            5, 10, 10,-20,-20, 10, 10,  5,
            0,  0,  0,  0,  0,  0,  0,  0
    };


    private static final int[] KNIGHT_PST = {
            -50,-40,-30,-30,-30,-30,-40,-50,
            -40,-20,  0,  0,  0,  0,-20,-40,
            -30,  0, 10, 15, 15, 10,  0,-30,
            -30,  5, 15, 20, 20, 15,  5,-30,
            -30,  0, 15, 20, 20, 15,  0,-30,
            -30,  5, 10, 15, 15, 10,  5,-30,
            -40,-20,  0,  5,  5,  0,-20,-40,
            -50,-40,-30,-30,-30,-30,-40,-50
    };


    private static final int[] BISHOP_PST = {
            -20,-10,-10,-10,-10,-10,-10,-20,
            -10,  0,  0,  0,  0,  0,  0,-10,
            -10,  0,  5, 10, 10,  5,  0,-10,
            -10,  5,  5, 10, 10,  5,  5,-10,
            -10,  0, 10, 10, 10, 10,  0,-10,
            -10, 10, 10, 10, 10, 10, 10,-10,
            -10,  5,  0,  0,  0,  0,  5,-10,
            -20,-10,-10,-10,-10,-10,-10,-20
    };


    private static final int[] ROOK_PST = {
            0,  0,  0,  0,  0,  0,  0,  0,
            5, 10, 10, 10, 10, 10, 10,  5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            0,  0,  0,  5,  5,  0,  0,  0
    };


    private static final int[] QUEEN_PST = {
            -20,-10,-10, -5, -5,-10,-10,-20,
            -10,  0,  0,  0,  0,  0,  0,-10,
            -10,  0,  5,  5,  5,  5,  0,-10,
            -5,  0,  5,  5,  5,  5,  0, -5,
            0,  0,  5,  5,  5,  5,  0, -5,
            -10,  5,  5,  5,  5,  5,  0,-10,
            -10,  0,  5,  0,  0,  0,  0,-10,
            -20,-10,-10, -5, -5,-10,-10,-20
    };


    private static final int[] KING_PST = {
            -30,-40,-40,-50,-50,-40,-40,-30,
            -30,-40,-40,-50,-50,-40,-40,-30,
            -30,-40,-40,-50,-50,-40,-40,-30,
            -30,-40,-40,-50,-50,-40,-40,-30,
            -20,-30,-30,-40,-40,-30,-30,-20,
            -10,-20,-20,-20,-20,-20,-20,-10,
            20, 20,  0,  0,  0,  0, 20, 20,
            20, 30, 10,  0,  0, 10, 30, 20
    };


    public MySensorArray() {}
    private static double pieceValue ( final Piece piece){
        //standard piece values, king is 0 because you can't ever capture it
        switch (piece) {
            case PAWN:
                return 1.0;
            case KNIGHT:
                return 3.0;
            case BISHOP:
                return 3.0;
            case ROOK:
                return 5.0;
            case QUEEN:
                return 9.0;
            default:
                return 0.0;

        }
    }


    //how many of a piece type one color has
    private static int count(final BoardView board, final Color color, final Piece piece) {

        //count bits instead of making a list
        return Long.bitCount(board.getBitboard(color, piece));

    }


    //total weighted material for one color
    private static double material(final BoardView board, final Color color) {
        double total = 0.0;

        for (Piece piece : Piece.values()) {
            total += pieceValue(piece) * count(board, color, piece);

        }
        return total;
    }


    //total pawn progress for one color
    //white pawns start on rakn 1 adn move up, black pawns start on rank 6 and move down
    private static double pawnAdvancement (final BoardView board, final Color color) {
        double total = 0.0;
        for (Coordinate c : board.getPieces(color, Piece.PAWN)) {

            if (color == Color.WHITE) {
                total += c.rank() - 1;
            } else {
                total += 6 - c.rank();
            }
        }
        return total;
    }

    //which table goes with which piece
    private static int[] pstFor(final Piece piece) {
        switch (piece) {
            case PAWN:
                return PAWN_PST;
            case KNIGHT:
                return KNIGHT_PST;
            case BISHOP:
                return BISHOP_PST;
            case ROOK:
                return ROOK_PST;
            case QUEEN:
                return QUEEN_PST;
            default:
                return KING_PST;
        }
    }

    //sum of square bonuses for one color, black reads the table upside down
    private static double pst(final BoardView board, final Color color) {
        double total = 0.0;
        for (Piece piece : Piece.values()) {
            int[] table = pstFor(piece);
            for (Coordinate c : board.getPieces(color, piece)) {
                int row = (color == Color.WHITE) ? (7 - c.rank()) : c.rank();
                total += table[row * 8 + c.file()];
            }
        }
        return total;
    }

    //pawns with no enemy pawn ahead of them on their file or the files next to it
    private static int passedPawns(final List<Coordinate> mine, final List<Coordinate> theirs,
                                   final Color color) {
        int passed = 0;

        for (Coordinate p : mine) {

            boolean blocked = false;
            for (Coordinate q : theirs) {

                boolean ahead = (color == Color.WHITE) ? q.rank() > p.rank() : q.rank() < p.rank();
                if (ahead && Math.abs(q.file() - p.file()) <= 1) {
                    blocked = true;
                    break;

                }
            }

            if (!blocked) {

                passed++;

            }
        }
        return passed;
    }

    //extra pawns stacked on the same file
    private static int doubledPawns(final List<Coordinate> mine) {
        int[] perFile = new int[8];
        for (Coordinate p : mine) {

            perFile[p.file()]++;

        }
        int doubled = 0;
        for (int n : perFile) {

            if (n > 1) {
                doubled += n - 1;
            }
        }
        return doubled;
    }

    //pawns with no frendly pawn on either neighboring file
    private static int isolatedPawns(final List<Coordinate> mine) {
        int[] perFile = new int[8];
        for (Coordinate p : mine) {
            perFile[p.file()]++;
        }
        int isolated = 0;
        for (Coordinate p : mine) {

            int f = p.file();
            boolean left = f > 0 && perFile[f - 1] > 0;
            boolean right = f < 7 && perFile[f + 1] > 0;
            if (!left && !right) {
                isolated++;
            }
        }
        return isolated;
    }

    //own pawns right in front of the king, max 3 counted
    private static int kingShield(final BoardView board, final List<Coordinate> mine, final Color
            color) {
        List<Coordinate> kings = board.getPieces(color, Piece.KING);
        if (kings.isEmpty()) {

            return 0;
        }

        Coordinate k = kings.get(0);
        int dir = (color == Color.WHITE) ? 1 : -1;
        int shield = 0;
        for (Coordinate p : mine) {

            int dr = (p.rank() - k.rank()) * dir;
            if ((dr == 1 || dr == 2) && Math.abs(p.file() - k.file()) <= 1) {
                shield++;
            }
        }
        return Math.min(shield, 3);
    }

    //keeps a feature inside -1..1
    private static double clamp(final double x) {

        return Math.max(-1.0, Math.min(1.0, x)); }

    private static int idx(final Color color) {
        return color == Color.WHITE ? 0 : 1; }

    //features straight from a board so the search and the csv trainer can both use it
    public static Matrix boardFeatures(final BoardView board) {

        final Matrix features = Matrix.zeros(1, NUM_FEATURES);
        final Attacks attacks = new Attacks(board);

        //everything is white - black since model predicts prob white wins
        //scales picked so the usual spread is around 0.2-0.5 instead of tiny numbers of like 0.08
        double whiteMat = material(board, Color.WHITE);
        double blackMat = material(board, Color.BLACK);

        //0: weighted material difference, a 10 point lead or more is maxed out
        features.set(0,0, clamp((whiteMat - blackMat) / 10.0));

        //1-5: count difference per piece type
        features.set(0, 1, clamp((count(board, Color.WHITE, Piece.PAWN)   -
                count(board, Color.BLACK, Piece.PAWN))   / 4.0));
        features.set(0, 2, (count(board, Color.WHITE, Piece.KNIGHT) -
                count(board, Color.BLACK, Piece.KNIGHT)) / 2.0);

        features.set(0, 3, (count(board, Color.WHITE, Piece.BISHOP) -
                count(board, Color.BLACK, Piece.BISHOP)) / 2.0);
        features.set(0, 4, (count(board, Color.WHITE, Piece.ROOK)   -
                count(board, Color.BLACK, Piece.ROOK))   / 2.0);
        features.set(0, 5, clamp(count(board, Color.WHITE, Piece.QUEEN)  -
                count(board, Color.BLACK, Piece.QUEEN)));

        //6: whose turn it is: +1 white and -1 black
        double turn = (board.getCurrentColor() == Color.WHITE) ? 1.0 : -1.0;
        features.set(0, 6, turn);

        //7 - how much material is left overall, tells model if its early or late game
        features.set(0, 7, (whiteMat + blackMat) / (2.0 * MAX_MATERIAL));

        //8 - mobility of whoever moves next
        //0 legal moves mean checkmate or stalemate
        features.set(0, 8, clamp(turn * board.getLegalActions().size() / 60.0));

        //9: pawn advancement difference
        features.set(0, 9, clamp((pawnAdvancement(board, Color.WHITE) - pawnAdvancement(board,
                Color.BLACK)) / 15.0));

        List<Coordinate> whitePawns = board.getPieces(Color.WHITE, Piece.PAWN);
        List<Coordinate> blackPawns = board.getPieces(Color.BLACK, Piece.PAWN);

        //10: piece placement difference, rewards development, center and castled king
        features.set(0, 10, clamp((pst(board, Color.WHITE) - pst(board, Color.BLACK)) / 150.0));

        //11: bishop pair difference
        int whitePair = count(board, Color.WHITE, Piece.BISHOP) >= 2 ? 1 : 0;

        int blackPair = count(board, Color.BLACK, Piece.BISHOP) >= 2 ? 1 : 0;
        features.set(0, 11, whitePair - blackPair);

        //12: passed pawn difference
        features.set(0, 12, clamp((passedPawns(whitePawns, blackPawns, Color.WHITE) -
                passedPawns(blackPawns, whitePawns, Color.BLACK)) / 3.0));

        //13: doubled pawn difference
        features.set(0, 13, clamp((doubledPawns(whitePawns) - doubledPawns(blackPawns)) / 3.0));

        //14: isolated pawn difference
        features.set(0, 14, clamp((isolatedPawns(whitePawns) - isolatedPawns(blackPawns)) / 4.0));


        //15: king pawn shield difference
        features.set(0, 15, (kingShield(board, whitePawns, Color.WHITE) -
                kingShield(board, blackPawns, Color.BLACK)) / 3.0);

        //16-17: what the side to move has hanging, it can usually save one so the 2nd is the real loss
        //negative when white is the one in trouble, same as white - black everywhere else
        double[] threats = threatsOnSideToMove(board, attacks);

        double sign = board.getCurrentColor() == Color.WHITE ? -1.0 : 1.0;
        features.set(0, 16, sign * threats[0] / 9.0);
        features.set(0, 17, clamp(sign * threats[1] / 5.0));

        //the board itself, one input per (color, piece, square)
        for (Color color : COLORS) {

            for (Piece piece : Piece.values()) {

                long bits = board.getBitboard(color, piece);
                int start = BOARD_START + (idx(color) * 6 + piece.ordinal()) * 64;
                while (bits != 0) {

                    features.set(0, start + Long.numberOfTrailingZeros(bits), 1.0);
                    bits &= bits - 1;

                }
            }
        }

        //attack maps, a cheaper attacker is a bigger number since it's the more dangerous one
        for (int c = 0; c < 2; c++) {
            for (int sq = 0; sq < 64; sq++) {
                features.set(0, ATTACK_START + c * 64 + sq, attackerScore(attacks.cheapest[c][sq]));
            }
        }

        if (USE_EXTRA) {
            extraFeatures(board, attacks, features);
        }
        return features;
    }

    //where a knight or king can go from each square
    private static final long[] KNIGHT_ATTACKS = new long[64];
    private static final long[] KING_ATTACKS = new long[64];

    static {
        int[][] knight = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        int[][] king = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};


        for (int sq = 0; sq < 64; sq++) {
            KNIGHT_ATTACKS[sq] = jumps(sq, knight);
            KING_ATTACKS[sq] = jumps(sq, king);

        }
    }

    //squares one jump away, skip ones that go off the board
    private static long jumps ( final int sq, final int[][] offsets){
        long bits = 0L;
        for (int[] o : offsets) {

            int f = (sq % 8) + o[0];
            int r = (sq / 8) + o[1];
            if (f >= 0 && f < 8 && r >= 0 && r < 8) {
                bits |= 1L << (r * 8 + f);

            }
        }
        return bits;
    }

    private static final long FILE_A = 0x0101010101010101L;
    private static final long FILE_H = 0x8080808080808080L;

    //d4 e4 d5 e5, and the ring of 12 squares around them
    private static final long CENTER = (1L << 27) | (1L << 28) | (1L << 35) | (1L << 36);
    private static final long CENTER_RING = 0x00003C3C3C3C0000L & ~CENTER;


    //value used for the cheapest attacker, king is 10 so it still counts
    private static int attackerValue(final Piece piece) {
        switch (piece) {
            case PAWN:
                return 1;
            case KNIGHT:
            case BISHOP:
                return 3;
            case ROOK:
                return 5;
            case QUEEN:
                return 9;
            default:
                return 10;
        }
    }

    //what goes in the attack map: pawn 1, knight/bishop 0.75, rook 0.5, queen 0.25, king 0.1, nothing 0
    private static double attackerScore(final int value) {
        switch (value) {

            case 1:
                return 1.0;
            case 3:
                return 0.75;
            case 5:
                return 0.5;
            case 9:
                return 0.25;
            case 10:
                return 0.1;
            default:
                return 0.0;
        }
    }

    //who attacks what, worked out once per position and shared by all the features
    private static final class Attacks {

        //cheapest attacker on each square, 99 means nothing hits it
        final int[][] cheapest = new int[2][64];

        //how many pieces hit each square
        final int[][] count = new int[2][64];

        //every square a color hits, and just the ones its pawns hit
        final long[] all = new long[2];
        final long[] byPawns = new long[2];

        //each knihgt, bishop, rook, queen and king with the squares it hits
        final int[][] from = new int[2][16];
        final Piece[][] type = new Piece[2][16];
        final long[][] hits = new long[2][16];
        final int[] numPieces = new int[2];


        Attacks(final BoardView board) {
            long occupied = board.getBitboard();
            Piece[] pieces = {Piece.KNIGHT, Piece.BISHOP, Piece.ROOK, Piece.QUEEN, Piece.KING};

            for (Color color : COLORS) {

                int c = idx(color);
                Arrays.fill(cheapest[c], 99);

                //pawns only capture diagonally forward
                long pawns = board.getBitboard(color, Piece.PAWN);
                long left = color == Color.WHITE ? (pawns & ~FILE_A) << 7 : (pawns & ~FILE_A) >>> 9;
                long right = color == Color.WHITE ? (pawns & ~FILE_H) << 9 : (pawns & ~FILE_H) >>> 7;
                addSquares(c, left, 1);
                addSquares(c, right, 1);
                byPawns[c] = left | right;

                for (Piece piece : pieces) {
                    long bits = board.getBitboard(color, piece);
                    while (bits != 0) {
                        int sq = Long.numberOfTrailingZeros(bits);
                        bits &= bits - 1;

                        long targets = attacksFrom(piece, sq, occupied);
                        if (numPieces[c] < 16) {
                            from[c][numPieces[c]] = sq;
                            type[c][numPieces[c]] = piece;
                            hits[c][numPieces[c]] = targets;
                            numPieces[c]++;
                        }
                        addSquares(c, targets, attackerValue(piece));
                    }
                }
            }
        }

        private void addSquares(final int c, long targets, final int value) {
            all[c] |= targets;
            while (targets != 0) {
                int sq = Long.numberOfTrailingZeros(targets);
                targets &= targets - 1;
                count[c][sq]++;
                if (value < cheapest[c][sq]) {
                    cheapest[c][sq] = value; }
            }
        }
    }

    //squares a knight, bishop, rook, queen or king on sq hits
    private static long attacksFrom(final Piece piece, final int sq, final long occupied) {
        switch (piece) {
            case KNIGHT:
                return KNIGHT_ATTACKS[sq];
            case BISHOP:
                return slide(sq, occupied, true, false);
            case ROOK:
                return slide(sq, occupied, false, true);
            case QUEEN:
                return slide(sq, occupied, true, true);
            default:
                return KING_ATTACKS[sq];
        }
    }

    //bishops rooks and queens, a ray stops at the first piece in the way
    private static long slide(final int sq, final long occupied, final boolean diagonal, final boolean straight) {
        long targets = 0L;
        for (int df = -1; df <= 1; df++) {
            for (int dr = -1; dr <= 1; dr++) {
                if (df == 0 && dr == 0){
                    continue;
                }

                //skip directions this piece can't move in
                boolean isDiagonal = df != 0 && dr != 0;
                if ((isDiagonal && !diagonal) || (!isDiagonal && !straight)) {
                    continue;
                }

                int f = sq % 8 + df;
                int r = sq / 8 + dr;
                while (f >= 0 && f < 8 && r >= 0 && r < 8) {
                    int to = r * 8 + f;
                    targets |= 1L << to;
                    if ((occupied & (1L << to)) != 0) {
                        break;
                    }
                    f += df;
                    r += dr;
                }
            }
        }
        return targets;
    }

    //biggest and 2nd biggest thing the side to move could lose
    //in danger = attacked and either undefended or attacked by something cheaper
    private static double[] threatsOnSideToMove (final BoardView board, final Attacks attacks) {

        Color me = board.getCurrentColor();
        int mine = idx(me);
        int theirs = 1 - mine;

        double first = 0.0;

        double second = 0.0;
        Piece[] types = {Piece.PAWN, Piece.KNIGHT, Piece.BISHOP, Piece.ROOK, Piece.QUEEN};

        for (Piece p : types) {

            double value = pieceValue(p);
            long bits = board.getBitboard(me, p);

            while (bits != 0) {
                int sq = Long.numberOfTrailingZeros(bits);
                bits &= bits - 1;
                if (attacks.cheapest[theirs][sq] == 99) {
                    continue;

                }

                double loss = (attacks.count[mine][sq] == 0) ? value
                        : Math.max(0.0, value - attacks.cheapest[theirs][sq]);
                if (loss > first) {
                    second = first;
                    first = loss;
                }
                else if (loss > second) {
                    second = loss;
                }
            }
        }
        return new double[] {first, second};
    }

    //rank counted from that color's side, 0 is its back rank
    private static int relativeRank(final Color color, final int sq) {
        return color == Color.WHITE ? sq / 8 : 7 - sq / 8; }

    //king moves needed to get from like a to b
    private static int kingDistance(final int a, final int b) {
        return Math.max(Math.abs(a % 8 - b % 8), Math.abs(a / 8 - b / 8)); }

    //0 on the 4 middle squares up to 6 in a corner
    private static int centerDistance(final int sq) {
        int f = sq % 8;
        int r = sq / 8;
        return Math.max(3 - f, f - 4) + Math.max(3 - r, r - 4);
    }

    //which piece of this color sits on sq (null if none)
    private static Piece pieceAt(final BoardView board, final Color color, final int sq) {
        for (Piece piece : Piece.values()) {

            if ((board.getBitboard(color, piece) & (1L << sq)) != 0) {

                return piece;
            }
        }
        return null;
    }

    //no enemy pawn in front of it on its file or the files next to it
    private static boolean isPassed(final Color color, final int sq, long enemyPawns) {
        while (enemyPawns != 0) {
            int q = Long.numberOfTrailingZeros(enemyPawns);
            enemyPawns &= enemyPawns - 1;
            boolean ahead = color == Color.WHITE ? q / 8 > sq / 8 : q / 8 < sq / 8;
            if (ahead && Math.abs(q % 8 - sq % 8) <= 1) {
                return false;
            }
        }
        return true;
    }

    //enemy pieces in hits worth more than the attacker, the king always counts
    private static int biggerTargets(final BoardView board, final Color enemy, final long hits, final int value) {
        int n = 0;

        for (Piece piece : Piece.values()) {

            if (piece == Piece.KING || attackerValue(piece) > value) {

                n += Long.bitCount(hits & board.getBitboard(enemy, piece));
            }
        }
        return n;
    }

    //walks out from the king, an own piece followed by an enemy slider that moves that way is pinned
    private static double pinnedValue(final BoardView board, final Color color, final int king) {
        Color enemy = color.getOtherColor();
        long own = board.getBitboard(color);
        long occupied = board.getBitboard();
        long straightSliders = board.getBitboard(enemy, Piece.ROOK) | board.getBitboard(enemy, Piece.QUEEN);
        long diagonalSliders = board.getBitboard(enemy, Piece.BISHOP) | board.getBitboard(enemy, Piece.QUEEN);

        double total = 0.0;
        for (int df = -1; df <= 1; df++) {
            for (int dr = -1; dr <= 1; dr++) {
                if (df == 0 && dr == 0) {
                    continue;
                }
                long sliders = (df != 0 && dr != 0) ? diagonalSliders : straightSliders;
                int blocker = -1;
                int f = king % 8 + df;
                int r = king / 8 + dr;
                while (f >= 0 && f < 8 && r >= 0 && r < 8) {
                    long bit = 1L << (r * 8 + f);
                    if ((occupied & bit) != 0) {
                        if (blocker < 0) {
                            //first piece has to be ours to be pinned
                            if ((own & bit) == 0) {
                                break;
                            }
                            blocker = r * 8 + f;
                        } else {
                            if ((sliders & bit) != 0) {
                                total += pieceValue(pieceAt(board, color, blocker));
                            }
                            break;
                        }
                    }
                    f += df;
                    r += dr;
                }
            }
        }
        return total;
    }

    //puts a white/black pair of extra features in place
    private static void setPair(final Matrix features, final int pair, final int c, final double value) {
        features.set(0, EXTRA_START + 2 * pair + c, value); }

    //extra hand made features, each one is worked out for whit and for black
    private static void extraFeatures(final BoardView board, final Attacks attacks, final Matrix features) {

        //how far into the endgame we are, 0 with every piece on and 1 with only kings and pawns
        double nonPawn = 0.0;
        for (Color color : COLORS) {
            nonPawn += material(board, color) - count(board, color, Piece.PAWN);
        }
        double endgame = Math.max(0.0, Math.min(1.0, 1.0 - nonPawn / 62.0));

        for (Color color : COLORS) {
            int c = idx(color);
            int e = 1 - c;
            Color enemy = color.getOtherColor();
            long own = board.getBitboard(color);
            long ownKingBits = board.getBitboard(color, Piece.KING);
            long enemyKingBits = board.getBitboard(enemy, Piece.KING);
            if (ownKingBits == 0 || enemyKingBits == 0) {
                continue;
            }
            int ownKing = Long.numberOfTrailingZeros(ownKingBits);
            int enemyKing = Long.numberOfTrailingZeros(enemyKingBits);

            //0: king danger, enemy pieces hitting the squares around our king (queen counts most)
            long zone = KING_ATTACKS[ownKing] | (1L << ownKing);
            double danger = Long.bitCount(attacks.byPawns[e] & zone);
            for (int i = 0; i < attacks.numPieces[e]; i++) {
                Piece p = attacks.type[e][i];
                if (p == Piece.KING) {
                    continue;
                }
                double weight = p == Piece.QUEEN ? 5 : (p == Piece.ROOK ? 3 : 2);
                danger += weight * Long.bitCount(attacks.hits[e][i] & zone);
            }
            setPair(features, 0, c, clamp(danger / 30.0));

            //1: value of our pieces pinned to our king
            setPair(features, 1, c, clamp(pinnedValue(board, color, ownKing) / 9.0));

            //2: back rank weakness, king stuck on its back rank with no way out and enemy rooks or queens around
            long enemyHeavy = board.getBitboard(enemy, Piece.ROOK) | board.getBitboard(enemy, Piece.QUEEN);
            if (relativeRank(color, ownKing) == 0 && enemyHeavy != 0) {
                int r = ownKing / 8 + (color == Color.WHITE ? 1 : -1);
                boolean escape = false;
                for (int f = ownKing % 8 - 1; f <= ownKing % 8 + 1; f++) {
                    if (f < 0 || f > 7) {
                        continue;
                    }
                    int sq = r * 8 + f;
                    if ((own & (1L << sq)) == 0 && attacks.cheapest[e][sq] == 99) {
                        escape = true;
                    }
                }
                setPair(features, 2, c, escape ? 0.0 : 1.0);
            }

            //3:forks, one of our pieces hitting 2+ enemy pieces worth more than it (or the king)
            int forks = 0;
            long pawns = board.getBitboard(color, Piece.PAWN);
            while (pawns != 0) {
                long one = pawns & -pawns;
                pawns &= pawns - 1;
                long hit = color == Color.WHITE ? ((one & ~FILE_A) << 7) | ((one & ~FILE_H) << 9)
                        : ((one & ~FILE_A) >>> 9) | ((one & ~FILE_H) >>> 7);
                if (biggerTargets(board, enemy, hit, 1) >= 2) {
                    forks++;
                }
            }
            for (int i = 0; i < attacks.numPieces[c]; i++) {
                Piece p = attacks.type[c][i];
                if (p != Piece.KING && biggerTargets(board, enemy, attacks.hits[c][i], attackerValue(p)) >= 2) {
                    forks++;
                }
            }
            setPair(features, 3, c, clamp(forks / 2.0));


            //4: loose pieces, knights bishops rooks queens nothing of ours defends
            //5: value of our pieces attacked by something cheaper
            int loose = 0;
            double attackedByCheaper = 0.0;
            Piece[] types = {Piece.PAWN, Piece.KNIGHT, Piece.BISHOP, Piece.ROOK, Piece.QUEEN};
            for (Piece p : types) {
                long bits = board.getBitboard(color, p);
                while (bits != 0) {
                    int sq = Long.numberOfTrailingZeros(bits);
                    bits &= bits - 1;
                    if (p != Piece.PAWN && attacks.count[c][sq] == 0) {
                        loose++;
                    }
                    if (attacks.cheapest[e][sq] < attackerValue(p)) {
                        attackedByCheaper += attackerValue(p);
                    }
                }
            }
            setPair(features, 4, c, clamp(loose / 4.0));
            setPair(features, 5, c, clamp(attackedByCheaper / 9.0));

            //6:trapped pieces, attacked with at most 1 safe square to run to
            //mobility block: safe moves (not onto our own pieces or squares enemy pawns hit) per piece type
            int trapped = 0;
            double[] mobility = new double[4];
            for (int i = 0; i < attacks.numPieces[c]; i++) {
                Piece p = attacks.type[c][i];
                if (p == Piece.KING) {
                    continue;
                }
                long safe = attacks.hits[c][i] & ~own & ~attacks.byPawns[e];
                mobility[p.ordinal() - 1] += Long.bitCount(safe);
                if (attacks.cheapest[e][attacks.from[c][i]] != 99 && Long.bitCount(safe & ~attacks.all[e]) <= 1) {
                    trapped++;
                }
            }
            setPair(features, 6, c, clamp(trapped / 2.0));
            double[] mobilityScale = {16.0, 26.0, 28.0, 27.0};
            for (int t = 0; t < 4; t++) {
                features.set(0, EXTRA_START + 36 + c * 4 + t, clamp(mobility[t] / mobilityScale[t]));
            }

            //7: center control, every hit on the middle 4 squares plus which ring squares we cover
            double center = Long.bitCount(attacks.all[c] & CENTER_RING);
            long middle = CENTER;
            while (middle != 0) {

                center += attacks.count[c][Long.numberOfTrailingZeros(middle)];
                middle &= middle - 1;
            }
            setPair(features, 7, c, clamp(center / 16.0));

            //8: outposts, knight or bishop up the board, guarded by a pawn, and no enemy pawn can ever kick it
            long enemyPawns = board.getBitboard(enemy, Piece.PAWN);
            long ownPawns = board.getBitboard(color, Piece.PAWN);
            int outposts = 0;
            long minors = board.getBitboard(color, Piece.KNIGHT) | board.getBitboard(color, Piece.BISHOP);
            while (minors != 0) {

                int sq = Long.numberOfTrailingZeros(minors);
                minors &= minors - 1;
                int rel = relativeRank(color, sq);
                if (rel < 3 || rel > 5 || (attacks.byPawns[c] & (1L << sq)) == 0) {
                    continue;
                }

                boolean kickable = false;
                long ep = enemyPawns;
                while (ep != 0) {

                    int q = Long.numberOfTrailingZeros(ep);
                    ep &= ep - 1;
                    boolean ahead = color == Color.WHITE ? q / 8 > sq / 8 : q / 8 < sq / 8;
                    if (ahead && Math.abs(q % 8 - sq % 8) == 1) {
                        kickable = true;
                    }
                }

                if (!kickable) {
                    outposts++;
                }
            }
            setPair(features, 8, c, clamp(outposts / 2.0));

            //9: rooks on open files (1) or files with no pawn of ours (0.5)
            //10-rooks on the 7th rank
            double rookFiles = 0.0;
            int seventh = 0;
            long rooks = board.getBitboard(color, Piece.ROOK);
            while (rooks != 0) {
                int sq = Long.numberOfTrailingZeros(rooks);
                rooks &= rooks - 1;
                long file = FILE_A << (sq % 8);
                if ((ownPawns & file) == 0) {
                    rookFiles += (enemyPawns & file) == 0 ? 1.0 : 0.5;
                }
                if (relativeRank(color, sq) == 6) {
                    seventh++;
                }
            }
            setPair(features, 9, c, clamp(rookFiles / 2.0));
            setPair(features, 10, c, clamp(seventh / 2.0));

            //11: how far our best passed pawn has gotten, 1 is one step from promoting
            //12: unstoppable passer, enemy has only pawns left and its king can't catch ours
            double bestPasser = 0.0;
            boolean unstoppable = false;
            boolean enemyOnlyPawns = material(board, enemy) == count(board, enemy, Piece.PAWN);
            long passers = ownPawns;
            while (passers != 0) {

                int sq = Long.numberOfTrailingZeros(passers);
                passers &= passers - 1;
                if (!isPassed(color, sq, enemyPawns)) {
                    continue;
                }

                int rel = relativeRank(color, sq);
                bestPasser = Math.max(bestPasser, (rel - 1) / 5.0);
                if (enemyOnlyPawns) {
                    int moves = Math.min(5, 7 - rel);
                    int promotion = (color == Color.WHITE ? 56 : 0) + sq % 8;
                    int catchUp = kingDistance(enemyKing, promotion);
                    if (board.getCurrentColor() == enemy) {
                        catchUp--;
                    }
                    if (catchUp > moves) {
                        unstoppable = true;
                    }
                }
            }
            setPair(features, 11, c, bestPasser);
            setPair(features, 12, c, unstoppable ? 1.0 : 0.0);

            //13: endgame king activity, kings should come to the middle once the pieces are gone
            setPair(features, 13, c, endgame * (1.0 - centerDistance(ownKing) / 6.0));

            //14: mop up, when were ahead push their king to the edge and walk ours up to it
            double lead = material(board, color) - material(board, enemy);
            if (lead >= 2) {
                setPair(features, 14, c, endgame * (0.5 * centerDistance(enemyKing) / 6.0
                        + 0.5 * (1.0 - kingDistance(ownKing, enemyKing) / 7.0)));
            }

            //15-16: can still castle, guessed from king and rook still on their starting squares
            int home = color == Color.WHITE ? 4 : 60;
            long ownRooks = board.getBitboard(color, Piece.ROOK);
            setPair(features, 15, c, ownKing == home && (ownRooks & (1L << (home + 3))) != 0 ? 1.0 : 0.0);
            setPair(features, 16, c, ownKing == home && (ownRooks & (1L << (home - 4))) != 0 ? 1.0 : 0.0);

            //17: in check
            setPair(features, 17, c, attacks.cheapest[e][ownKing] != 99 ? 1.0 : 0.0);
        }
    }

    //one private board per evaluator call, settle plays captures on it and takes them back
    //copying the whole game for every capture (what apply does) was most of my search time
    private static final class ScratchBoard extends BoardView {

        ScratchBoard(final BoardView parent) {
            super(parent); }

        void push (final Action action){
            if (!board.doMove(action.toMove())) {
                throw new IllegalStateException("move from the legal list was rejected");
            }
            legalActions = calculateLegalActions(board);
        }

        //undo the last move and put back the move list we already had for that position
        void pop(final List<Action> previousActions) {
            board.undoMove();
            legalActions = previousActions;
        }

        //no legal moves (like a mate or stalemate) or a draw by rule
        boolean terminal() {
            return legalActions.isEmpty() || board.isDraw(); }
    }


    public Matrix getSensorValues(final GenericGame state, final Action action) throws Exception {
        // this is how you can get the next state s' by running t(s,a)
        // if you want your evaluator to predict utilities. this is only possible because chess
        // is a deterministic game.

        GameView parent = (GameView) state;
        ScratchBoard board = new ScratchBoard(parent.getBoard());
        board.push(action);

        //same as before: only settle if the move didn't end the game
        if (!board.terminal() && parent.getNumStrikesRemaining(Color.WHITE) > 0
                && parent.getNumStrikesRemaining(Color.BLACK) > 0) {

            //bestLine[d] is the best capture sequence found with d plies left
            Action[][] bestLine = new Action[SETTLE_DEPTH + 1][SETTLE_DEPTH + 1];
            double stand = material(board, board.getCurrentColor())
                    - material(board, board.getCurrentColor().getOtherColor());

            settle(board, stand, SETTLE_DEPTH, -1e9, 1e9, bestLine);

            //replay the winning captures so the features see the quiet position
            for (Action move : bestLine[SETTLE_DEPTH]) {
                if (move == null) {
                    break;
                }
                board.push(move);
            }
        }
        return boardFeatures(board);
    }


    //how many captures deep we play out before scoring
    private static final int SETTLE_DEPTH = 4;

    //biggest victim first, smallest attacker first
    private static double priority (final BoardView board, final Action move){
        Piece victim = board.getPiece(move.to());
        return (victim == null ? 0 : 10 * pieceValue(victim)) - pieceValue(move.piece());
    }


    //tiny capture only search on material, side to move can always stop capturing
    //stand = material for the side to move minus the other side
    private static double settle(final ScratchBoard board, final double stand, final int depth,
                                 double alpha, final double beta, final Action[][] bestLine) {

        bestLine[depth][0] = null;
        if (depth == 0 || stand >= beta) {
            return stand;
        }

        double best = stand;
        alpha = Math.max(alpha, stand);

        List<Action> previousActions = board.getLegalActions();
        List<Action> captures = new ArrayList<>();
        for (Action move : previousActions) {
            if (move.promotion() != null || board.getPiece(move.to()) != null) {
                captures.add(move);
            }
        }
        captures.sort((a, b) -> Double.compare(priority(board, b), priority(board, a)));

        for (Action move : captures) {

            Piece victim = board.getPiece(move.to());
            double gain = victim == null ? 0 : pieceValue(victim);
            if (move.promotion() != null) {
                gain += pieceValue(move.promotion()) - 1;
            }

            //even winning this piece for free can't beat what we have (the other side can always stop capturing), skip it
            if (stand + gain <= best) {
                continue;
            }

            board.push(move);
            try {

                if (board.terminal()) {
                    continue;
                }

                double score = -settle(board, -stand - gain, depth - 1, -beta, -alpha, bestLine);
                if (score > best) {
                    best = score;
                    bestLine[depth][0] = move;
                    System.arraycopy(bestLine[depth - 1], 0, bestLine[depth], 1, depth);

                }
            } finally {
                board.pop(previousActions);
            }

            alpha = Math.max(alpha, best);
            if (alpha >= beta) {
                break;
            }
        }
        return best;
    }

}
