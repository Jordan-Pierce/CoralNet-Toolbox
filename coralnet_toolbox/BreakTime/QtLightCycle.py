# Credit: https://www.a1k0n.net/code/tron.html
# Algorithm: Google AI Challenge 2010 winner post-mortem
#   https://www.a1k0n.net/2010/03/04/google-ai-challenge-postmortem.html

import random
import time
from collections import deque


from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush, QFont
from PyQt5.QtWidgets import (QMainWindow, QMessageBox, QDialog, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QButtonGroup)

from coralnet_toolbox.Icons import get_icon, get_window_icon


# ----------------------------------------------------------------------------------------------------------------------
# Constants / Configurations
# ----------------------------------------------------------------------------------------------------------------------

BOARD_WIDTH  = 80
BOARD_HEIGHT = 60
CELL_SIZE    = 12

BACKGROUND_COLOR = QColor(0, 0, 0)
GRID_COLOR       = QColor(0, 100, 100)
PLAYER_COLOR     = QColor(255, 215, 0)
OPPONENT_COLOR   = QColor(255, 0, 0)

UP    = 0
DOWN  = 1
LEFT  = 2
RIGHT = 3

OPPOSITE = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
DELTA    = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}
NBRS     = ((-1, 0), (1, 0), (0, -1), (0, 1))

START_LIVES  = 3
MAX_ENEMIES  = 3    # one on level 1, two on level 2, three from level 3 on
MAX_QUEUED   = 3    # turns remembered ahead of the cycle
ROUND_DELAY  = 18   # ticks the board stays up after a round ends
LAPSE_TICKS  = 6    # how long an enemy rides on without thinking after a lapse
LAPSE_CHANCE = 0.0  # chance of a lapse per tick on level 1; 0.12 gives the player a fair chance
LAPSE_DROP   = 0.02 # how much that falls with each level
THINK_TIME   = 0.025 # seconds the enemies may think per tick, between them


# ----------------------------------------------------------------------------------------------------------------------
# LightCycle
# ----------------------------------------------------------------------------------------------------------------------

class LightCycle:
    """Represents a light cycle in the game."""

    def __init__(self, start_x, start_y, direction, color):
        self.x         = start_x
        self.y         = start_y
        self.direction = direction
        self.color     = color
        self.trail     = [(start_x, start_y)]
        self.alive     = True
        self.lapse     = 0      # ticks an enemy still rides on without thinking

    def move(self):
        if not self.alive:
            return
        dx, dy  = DELTA[self.direction]
        self.x += dx
        self.y += dy
        self.trail.append((self.x, self.y))

    def turn(self, new_direction):
        """Change direction unless it would be a 180-degree reversal."""
        if OPPOSITE[self.direction] != new_direction:
            self.direction = new_direction

    def check_collision(self, board_width, board_height, opponent_trail, obstacles):
        """Return True (and mark dead) if the cycle has crashed."""
        if self.x < 0 or self.x >= board_width or self.y < 0 or self.y >= board_height:
            self.alive = False; return True
        if (self.x, self.y) in self.trail[:-1]:
            self.alive = False; return True
        if (self.x, self.y) in opponent_trail:
            self.alive = False; return True
        if (self.x, self.y) in obstacles:
            self.alive = False; return True
        return False


# ----------------------------------------------------------------------------------------------------------------------
# LightCycleAI  --  based on the a1k0n algorithm
# ----------------------------------------------------------------------------------------------------------------------

class OutOfTime(Exception):
    """The enemy has used up its thinking time for this move."""


class LightCycleAI:
    """
    Light Cycle AI that hunts the player, after the Google AI Challenge 2010 winner.

      1. Minimax with alpha-beta pruning, over the whole board: which cells does
         each cycle reach first?  Taking cells from the player counts for more than
         gaining them, and the enemies share the job of boxing the player in.
      2. A pull towards the spot in front of the player, to cut them off.
      3. Endgame search once walled off, to outlast the player.

    It looks two moves ahead (one each), then further while its thinking time lasts,
    and plays the best move from the last depth it finished.

    The board is one big integer with a bit per cell, so spreading out from a cycle
    by one step in every direction is four shifts.  That makes it fast enough to
    look at the whole board thousands of times a second.
    """

    HUNT     = 1.5    # worth of a cell taken from the player, against one gained
    PURSUIT  = 1.0    # cost per cell of distance to the spot in front of the player
    TURN     = 6.0    # cost of turning, in cells; keeps the lines long and straight
    CRASH    = 100000
    REACH    = 120    # steps to spread out; more only matters in long corridors, and is slow

    def __init__(self, difficulty="Medium", enemies=1):
        cfg = {
            "Easy":   dict(search_depth=2, endgame_depth=3, mistake_chance=0.12),
            "Medium": dict(search_depth=4, endgame_depth=4, mistake_chance=0.06),
            "Hard":   dict(search_depth=4, endgame_depth=5, mistake_chance=0.02),
            "Insane": dict(search_depth=4, endgame_depth=6, mistake_chance=0.00),
        }.get(difficulty, dict(search_depth=4, endgame_depth=4, mistake_chance=0.06))

        self.search_depth   = cfg["search_depth"]    # even; past 4 it played no better, only more timidly
        self.think_time     = THINK_TIME / enemies
        self.deadline       = float('inf')
        self.endgame_depth  = cfg["endgame_depth"]
        self.mistake_chance = cfg["mistake_chance"]
        self.endgame_work   = 2700 // enemies   # cells the endgame search may fill per move

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sim(pos, d):
        dx, dy = DELTA[d]
        return (pos[0] + dx, pos[1] + dy)

    @staticmethod
    def _valid(bw, bh, occ, pos):
        x, y = pos
        return 0 <= x < bw and 0 <= y < bh and pos not in occ

    def _valid_dirs(self, pos, cur_dir, bw, bh, occ):
        return [d for d in (UP, DOWN, LEFT, RIGHT)
                if d != OPPOSITE[cur_dir] and self._valid(bw, bh, occ, self._sim(pos, d))]

    @staticmethod
    def _open_nbrs(bw, bh, occ, x, y):
        """Count free (non-wall, non-occupied) neighbours of (x, y)."""
        return sum(
            1 for dx, dy in NBRS
            if 0 <= x + dx < bw and 0 <= y + dy < bh and (x + dx, y + dy) not in occ
        )

    # ------------------------------------------------------------------
    # Board as bits
    # ------------------------------------------------------------------

    # Cell (x, y) is bit y * (width + 1) + x.  The extra column is never free, so
    # stepping off the left or right edge can't wrap onto the next row.

    @staticmethod
    def _bit(bw, pos):
        return 1 << (pos[1] * (bw + 1) + pos[0])

    def _free_cells(self, bw, bh, occ):
        free = 0
        for y in range(bh):
            free |= ((1 << bw) - 1) << (y * (bw + 1))
        for pos in occ:
            free &= ~self._bit(bw, pos)
        return free

    @staticmethod
    def _step(cell, d, row):
        if d == UP:
            return cell >> row
        if d == DOWN:
            return cell << row
        return cell >> 1 if d == LEFT else cell << 1

    @staticmethod
    def _flood(free, start, row):
        """All free cells connected to start, as bits."""
        room = edge = start
        while edge:
            edge  = (edge << 1 | edge >> 1 | edge << row | edge >> row) & free & ~room
            room |= edge
        return room

    # ------------------------------------------------------------------
    # Position evaluation  (called at minimax leaves)
    # ------------------------------------------------------------------

    def _evaluate(self, free, me, foe, foe_dir, mates, row):
        """
        Score for the enemy at `me` against the player at `foe`, in cells.

        All cycles spread out at the same time, and a cell belongs to whoever gets
        there first.  Cells reached at the same moment belong to nobody.
        """
        my_cells = foe_cells = 0
        a, b, c  = me, foe, mates
        for _ in range(self.REACH):
            if not (a or b):
                break
            na = (a << 1 | a >> 1 | a << row | a >> row) & free
            nb = (b << 1 | b >> 1 | b << row | b >> row) & free
            nc = (c << 1 | c >> 1 | c << row | c >> row) & free
            free &= ~(na | nb | nc)
            a = na & ~nb
            b = nb & ~(na | nc)
            c = nc & ~nb
            my_cells  += a.bit_count()
            foe_cells += b.bit_count()

        # Aim further ahead of the player the further away they are
        my_y,  my_x  = divmod(me.bit_length() - 1, row)
        foe_y, foe_x = divmod(foe.bit_length() - 1, row)
        lead   = (abs(my_x - foe_x) + abs(my_y - foe_y)) // 2
        dx, dy = DELTA[foe_dir]
        gap    = abs(my_x - foe_x - dx * lead) + abs(my_y - foe_y - dy * lead)

        return my_cells - self.HUNT * foe_cells - self.PURSUIT * gap

    # ------------------------------------------------------------------
    # Minimax with alpha-beta pruning
    # ------------------------------------------------------------------

    def _minimax(self, free, me, foe, foe_dir, mates, row,
                 depth, my_turn, alpha=float('-inf'), beta=float('inf')):
        if depth == 0:
            return self._evaluate(free, me, foe, foe_dir, mates, row)
        if time.perf_counter() > self.deadline:
            raise OutOfTime

        # Out of moves: the later that happens, the better for whoever it happens to
        if my_turn:
            best = -self.CRASH - depth
            for d in (UP, DOWN, LEFT, RIGHT):
                cell = self._step(me, d, row) & free
                if cell:
                    best  = max(best, self._minimax(free ^ cell, cell, foe, foe_dir, mates, row,
                                                    depth - 1, False, alpha, beta))
                    alpha = max(alpha, best)
                    if beta <= alpha:
                        break
        else:
            best = self.CRASH + depth
            for d in (UP, DOWN, LEFT, RIGHT):
                cell = self._step(foe, d, row) & free
                if cell:
                    best = min(best, self._minimax(free ^ cell, me, cell, d, mates, row,
                                                   depth - 1, True, alpha, beta))
                    beta = min(beta, best)
                    if beta <= alpha:
                        break
        return best

    # ------------------------------------------------------------------
    # Endgame: greedy search
    # ------------------------------------------------------------------

    def _greedy_fill_count(self, bw, bh, occ_in, pos, direction):
        """
        Run the greedy wall-hugging heuristic to completion from pos/direction.

        Always picks the next cell with the most surrounding walls (fewest open
        neighbours), which is the space-filling rule from the post-mortem Phase 2.
        Returns the number of additional squares filled.
        """
        occ   = set(occ_in)
        start = len(occ)
        x, y  = pos
        d     = direction

        while True:
            best_d     = None
            most_walls = -1
            for nd in (UP, DOWN, LEFT, RIGHT):
                if nd == OPPOSITE[d]:
                    continue
                np_ = self._sim((x, y), nd)
                if self._valid(bw, bh, occ, np_):
                    walls = 4 - self._open_nbrs(bw, bh, occ, np_[0], np_[1])
                    # Current direction wins tiebreaks (avoids unnecessary turns)
                    if walls > most_walls or (walls == most_walls and nd == d):
                        most_walls = walls
                        best_d     = nd
            if best_d is None:
                break
            np_ = self._sim((x, y), best_d)
            occ.add(np_)
            x, y = np_
            d    = best_d

        return len(occ) - start

    def _endgame_search(self, bw, bh, occ, my_pos, my_dir):
        """
        Fill as much space as possible once walled off from the player.

        Moves are ranked by the size of the room they lead to, then by how many
        walls they hug.  As the room shrinks, a search with _greedy_fill_count at
        its leaves takes over, as deep as endgame_work allows: searching a big
        room to full depth takes over a second and freezes the game.

        Returns the direction maximising reachable squares.
        """
        free  = self._free_cells(bw, bh, occ)
        moves = []
        for d in self._valid_dirs(my_pos, my_dir, bw, bh, occ):
            np_   = self._sim(my_pos, d)
            room  = self._flood(free, self._bit(bw, np_), bw + 1).bit_count()
            walls = 4 - self._open_nbrs(bw, bh, occ, *np_)
            moves.append(((room, walls, d == my_dir), d, np_))

        if not moves:
            return my_dir

        moves.sort(reverse=True)
        size  = moves[0][0][0]
        depth = 0
        while depth < self.endgame_depth and size * 3 ** (depth + 1) <= self.endgame_work:
            depth += 1
        if depth == 0:
            return moves[0][1]

        def dfs(pos, d, cur_occ, depth):
            if depth == 0:
                return self._greedy_fill_count(bw, bh, cur_occ, pos, d)
            best = 0
            for nd in self._valid_dirs(pos, d, bw, bh, cur_occ):
                np_  = self._sim(pos, nd)
                best = max(best, 1 + dfs(np_, nd, cur_occ | {np_}, depth - 1))
            return best

        # max() keeps the first of equal scores, which is the best ranked move
        return max(moves, key=lambda m: dfs(m[2], m[1], occ | {m[2]}, depth - 1))[1]

    # ------------------------------------------------------------------
    # Main move selection
    # ------------------------------------------------------------------

    def choose_direction(self, opponent, player, bw, bh, occ, mates=()):
        """
        Select the AI's next direction.  mates are the other enemies' positions.

        Pipeline:
          1. Now and then a lapse: ride on for a few ticks (difficulty scaling).
          2. Endgame (separated): greedy space-filling search.
          3. Otherwise: minimax look-ahead to box the player in.
        """
        my_pos = (opponent.x, opponent.y)
        my_dir = opponent.direction
        moves  = self._valid_dirs(my_pos, my_dir, bw, bh, occ)
        if not moves:
            return my_dir

        # A lapse gives the player an opening, but never rides into a wall
        if opponent.lapse == 0 and random.random() < self.mistake_chance:
            opponent.lapse = LAPSE_TICKS
        if opponent.lapse > 0:
            opponent.lapse -= 1
            if my_dir in moves:
                return my_dir

        start = time.perf_counter()
        row  = bw + 1
        free = self._free_cells(bw, bh, occ)
        me   = self._bit(bw, my_pos)
        foe  = self._bit(bw, (player.x, player.y))

        # Endgame: no way left to reach the player
        if not self._flood(free | foe, me, row) & foe:
            return self._endgame_search(bw, bh, occ, my_pos, my_dir)

        mate_cells = 0
        for pos in mates:
            mate_cells |= self._bit(bw, pos)

        moves.sort(key=lambda d: d != my_dir)       # straight on wins ties
        self.deadline = float('inf')                # the first pass always finishes

        for depth in range(2, self.search_depth + 1, 2):
            try:
                best_dir, best_score = self._best_move(free, me, my_dir, moves, foe, player.direction,
                                                       mate_cells, row, depth)
            except OutOfTime:
                break
            if len(moves) == 1 or abs(best_score) > self.CRASH / 2:
                break                               # no choice, or the round is decided
            moves.sort(key=lambda d: d != best_dir)  # best first cuts the next pass short
            self.deadline = start + self.think_time

        return best_dir

    def _best_move(self, free, me, my_dir, moves, foe, foe_dir, mates, row, depth):
        """Look `depth` moves ahead (both sides counted).  Returns (direction, score)."""
        foe_next   = (foe << 1 | foe >> 1 | foe << row | foe >> row) & free
        best_dir   = moves[0]
        best_score = float('-inf')

        for d in moves:
            cell  = self._step(me, d, row)
            cost  = 0 if d == my_dir else self.TURN
            score = self._minimax(free ^ cell, cell, foe, foe_dir, mates, row,
                                  depth - 1, False, alpha=best_score + cost) - cost
            # The player can enter this cell too: at best that's a draw
            if cell & foe_next:
                score = min(score, 0)
            if score > best_score:
                best_score = score
                best_dir   = d

        return best_dir, best_score


# ----------------------------------------------------------------------------------------------------------------------
# LightCycleGame  --  Qt window
# ----------------------------------------------------------------------------------------------------------------------

class LightCycleGame(QMainWindow):
    """
    Main game window, following the light cycle stage of the 1982 Tron arcade game.

    Everyone moves at the same moment.  A crashed enemy disappears along with its
    trail, clearing every enemy starts the next level with one more (up to three),
    and crashing costs a life.
    """

    def __init__(self, main_window, parent=None):
        super().__init__()
        self.main_window = main_window
        self.setWindowFlags(Qt.Window | Qt.CustomizeWindowHint |
                            Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
        self.setWindowIcon(get_window_icon("lightcycle.svg"))
        self.title = "Light Cycle Game"

        self.board_width  = BOARD_WIDTH
        self.board_height = BOARD_HEIGHT
        self.cell_size    = CELL_SIZE
        self.game_speed   = 150

        self.timer      = QTimer(self)
        self.difficulty = "Medium"

        self.player       = None
        self.opponents    = []
        self.ai           = None
        self.game_started = False
        self.title_timer  = 0
        self.obstacles    = set()

        self.level       = 1
        self.lives       = START_LIVES
        self.round_delay = 0         # ticks left before the next round starts
        self.turns       = deque()   # turns pressed but not made yet
        self.braking     = False     # Space is held
        self.coasting    = False     # the player sat out the last tick (braking)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def start_game(self):
        if hasattr(self, 'timer') and self.timer.isActive():
            self.timer.stop()
        try:
            self.timer.timeout.disconnect()
        except TypeError:
            pass

        self.difficulty = "Insane"
        self.game_speed = {"Easy": 120, "Medium": 80, "Hard": 55, "Insane": 55}[self.difficulty]

        msg = (
            "Welcome to Light Cycle!\n\n"
            "Rules:\n"
            "  - WASD to steer your cycle (gold), hold Space to slow down\n"
            "  - Avoid walls, your trail, and enemy trails (red)\n"
            "  - Enemies vanish with their trails when they crash\n"
            "  - Clear them all to reach the next level, with up to three enemies\n"
            f"  - You have {START_LIVES} lives\n\n"
            "Click OK to start."
        )
        if QMessageBox.information(self, "Light Cycle", msg, QMessageBox.Ok) == QMessageBox.Ok:
            self.level   = 1
            self.lives   = START_LIVES
            self.braking = False
            self.init_game()
            self.init_ui()
            self.timer.timeout.connect(self.update_game)
            self.timer.start(self.game_speed)
        else:
            self.close()

    def init_ui(self):
        w = self.board_width  * self.cell_size
        h = self.board_height * self.cell_size
        self.resize(w, h)
        self.setFixedSize(w, h)
        self.update_title()
        self.show()

    def update_title(self):
        self.setWindowTitle(f"{self.title} | Level {self.level} | Lives {self.lives}")

    def init_game(self):
        """Set up a round on the current level."""
        self.game_started = False

        # The player faces a column of evenly spaced enemies, ~60 cells away
        enemies     = min(self.level, MAX_ENEMIES)
        self.player = LightCycle(10, self.board_height // 2, RIGHT, PLAYER_COLOR)
        self.opponents = [
            LightCycle(self.board_width - 11, self.board_height * (i + 1) // (enemies + 1),
                       LEFT, OPPONENT_COLOR)
            for i in range(enemies)
        ]
        self.ai = LightCycleAI(self.difficulty, enemies)

        # Any lapses are most common on level 1 and fade level by level
        self.ai.mistake_chance = max(self.ai.mistake_chance,
                                     LAPSE_CHANCE - LAPSE_DROP * (self.level - 1))

        self.turns.clear()
        self.coasting    = False
        self.round_delay = 0
        self.update_title()

        # No random obstacles; pure strategy
        self.obstacles = set()

        self.game_started = True
        self.title_timer  = 10

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key_Space:
            self.braking = True
            return
        if not self.game_started or not self.player.alive:
            return
        key_map = {Qt.Key_W: UP, Qt.Key_S: DOWN, Qt.Key_A: LEFT, Qt.Key_D: RIGHT}
        if event.key() in key_map:
            # Queued and made one per move, so two quick presses make a tight
            # U-turn instead of reversing into the trail
            new  = key_map[event.key()]
            last = self.turns[-1] if self.turns else self.player.direction
            if new not in (last, OPPOSITE[last]) and len(self.turns) < MAX_QUEUED:
                self.turns.append(new)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.braking = False

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def paintEvent(self, event):
        painter = QPainter()
        painter.begin(self)

        painter.fillRect(self.rect(), BACKGROUND_COLOR)

        # Grid
        painter.setPen(QPen(GRID_COLOR, 2))
        for x in range(0, self.board_width * self.cell_size, self.cell_size):
            painter.drawLine(x, 0, x, self.board_height * self.cell_size)
        for y in range(0, self.board_height * self.cell_size, self.cell_size):
            painter.drawLine(0, y, self.board_width * self.cell_size, y)

        painter.setPen(Qt.NoPen)

        def draw_cycle(cycle, glow_rgba):
            painter.setBrush(QBrush(QColor(*glow_rgba)))
            for x, y in cycle.trail:
                painter.drawRect(x * self.cell_size - 1, y * self.cell_size - 1,
                                 self.cell_size + 2, self.cell_size + 2)
            painter.setBrush(QBrush(cycle.color))
            for x, y in cycle.trail:
                painter.drawRect(x * self.cell_size, y * self.cell_size,
                                 self.cell_size, self.cell_size)

        if self.player:
            draw_cycle(self.player,   (255, 0, 255, 100))
        for opponent in self.opponents:
            draw_cycle(opponent, (0, 255, 255, 100))

        # Obstacles
        painter.setBrush(QBrush(QColor(128, 128, 128)))
        for x, y in self.obstacles:
            painter.drawRect(x * self.cell_size, y * self.cell_size,
                             self.cell_size, self.cell_size)

        painter.end()

        # Title animation
        if self.title_timer > 0:
            painter.begin(self)
            painter.setFont(QFont('Arial', 36, QFont.Bold))
            colors = [QColor(255, 0, 255), QColor(0, 255, 255),
                      QColor(0, 255, 0),   QColor(255, 255, 0)]
            ci    = (self.title_timer // 10) % len(colors)
            title = "LIGHT CYCLES GAME"
            tr    = painter.fontMetrics().boundingRect(title)
            tx    = (self.width()  - tr.width())  // 2
            ty    = self.height() // 2
            glow  = [QColor(255, 0, 255, 150), QColor(0, 255, 255, 150)]
            gi    = (self.title_timer // 5) % len(glow)
            painter.setPen(glow[gi])
            for ox, oy in ((-2, -2), (2, -2), (-2, 2), (2, 2)):
                painter.drawText(tx + ox, ty + oy, title)
            painter.setPen(colors[ci])
            painter.drawText(tx, ty, title)
            painter.end()

    # ------------------------------------------------------------------
    # Game loop
    # ------------------------------------------------------------------

    def update_game(self):
        if not getattr(self, 'game_started', False):
            return

        if self.title_timer > 0:
            self.title_timer -= 1
            self.update()
            return

        # Leave the finished round on screen for a moment, then start the next
        if self.round_delay > 0:
            self.round_delay -= 1
            if self.round_delay == 0:
                self.init_game()
            self.update()
            return

        enemies = [o for o in self.opponents if o.alive]
        cycles  = [self.player] + enemies

        # Enemies all decide from the same board, before anyone moves
        occ = self.obstacles.union(*(c.trail for c in cycles))
        for enemy in enemies:
            mates = [(e.x, e.y) for e in enemies if e is not enemy]
            enemy.turn(self.ai.choose_direction(
                enemy, self.player, self.board_width, self.board_height, occ, mates))

        # Braking halves the player's speed: they sit out every other tick
        self.coasting = self.braking and not self.coasting
        if self.coasting:
            movers = enemies
        else:
            movers = cycles
            if self.turns:
                self.player.turn(self.turns.popleft())

        for cycle in movers:
            cycle.move()

        # Only a cycle that moved can crash, and all crashes count at once
        for cycle in movers:
            others = set().union(*(c.trail for c in cycles if c is not cycle))
            cycle.check_collision(self.board_width, self.board_height, others, self.obstacles)

        for enemy in enemies:
            if not enemy.alive:
                enemy.trail = []

        self.finish_round()
        self.update()

    def finish_round(self):
        """Work out whether the round is over, and what comes next."""
        enemies_left = any(o.alive for o in self.opponents)
        if self.player.alive and enemies_left:
            return

        if self.player.alive:
            self.level += 1
        elif enemies_left:
            self.lives -= 1
            self.update_title()
            if self.lives == 0:
                self.update()
                self.game_over(f"You crashed! You reached level {self.level}.")
                return
        # Otherwise the player went down with the last enemy: a draw, play it again

        self.round_delay = ROUND_DELAY

    # ------------------------------------------------------------------
    # Game over / cleanup
    # ------------------------------------------------------------------

    def game_over(self, message):
        if hasattr(self, 'timer') and self.timer.isActive():
            self.timer.stop()
        self.game_started = False
        reply = QMessageBox.question(self, "Game Over",
                                     f"{message}\n\nPlay again?",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.start_game()
        else:
            self.cleanup_and_close()

    def cleanup_and_close(self):
        if hasattr(self, 'timer') and self.timer.isActive():
            self.timer.stop()
        try:
            self.timer.timeout.disconnect()
        except TypeError:
            pass
        self.player       = None
        self.opponents    = []
        self.ai           = None
        self.game_started = False
        self.close()
        if hasattr(self, 'main_window') and self.main_window:
            if hasattr(self.main_window, 'current_game'):
                self.main_window.current_game = None

    def closeEvent(self, event):
        self.cleanup_and_close()
        event.accept()