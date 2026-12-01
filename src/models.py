from actr import Agent, DMReward, fresh_dm
from python_actr import PMNoise


class Baseline(Agent):
    def wildcard(goal='retrieving'):
        self.move = self.random.choice([m for m in self.Move])
        self.goal.set('waiting')
        self.opponent.play(self.move)


class WSLC(Agent):
    # biased toward loss chunks
    # proxy for participants who lose `encoding` more information as per Moerel et al. (2025)
    dm = fresh_dm()
    DMReward(dm, win=0.0, lose=0.2)
    pm_noise = PMNoise(noise=0.1)

    def stay_win(goal='retrieving', retrieval='outcome:?r', outcome='win', utility=1.0):
        self._fired = 'stay_win'
        self.goal.set('waiting')
        self.opponent.play(self.move)

    def shift_win(goal='retrieving', retrieval='outcome:?r', outcome='win', utility=0.0):
        self._fired = 'shift_win'
        self.move = self.random.choice([m for m in self.Move if m != self.move])
        self.goal.set('waiting')
        self.opponent.play(self.move)

    def stay_lose(goal='retrieving', retrieval='outcome:?r', outcome='!win', utility=0.0):
        self._fired = 'stay_lose'
        self.goal.set('waiting')
        self.opponent.play(self.move)

    def shift_lose(goal='retrieving', retrieval='outcome:?r', outcome='!win', utility=1.0):
        self._fired = 'shift_lose'
        self.move = self.random.choice([m for m in self.Move if m != self.move])
        self.goal.set('waiting')
        self.opponent.play(self.move)


class WCLS(Agent):
    dm = fresh_dm()
    DMReward(dm, win=0.0, lose=0.2)
    pm_noise = PMNoise(noise=0.1)

    def stay_win(goal='retrieving', retrieval='outcome:?r', outcome='win', utility=0.0):
        self._fired = 'stay_win'
        self.goal.set('waiting')
        self.opponent.play(self.move)

    def shift_win(goal='retrieving', retrieval='outcome:?r', outcome='win', utility=1.0):
        self._fired = 'shift_win'
        self.move = self.random.choice([m for m in self.Move if m != self.move])
        self.goal.set('waiting')
        self.opponent.play(self.move)

    def stay_lose(goal='retrieving', retrieval='outcome:?r', outcome='!win', utility=1.0):
        self._fired = 'stay_lose'
        self.goal.set('waiting')
        self.opponent.play(self.move)

    def shift_lose(goal='retrieving', retrieval='outcome:?r', outcome='!win', utility=0.0):
        self._fired = 'shift_lose'
        self.move = self.random.choice([m for m in self.Move if m != self.move])
        self.goal.set('waiting')
        self.opponent.play(self.move)


class WSLC_I(WSLC):
    # loss-shift imitates the opponent's last move instead of a random switch
    def shift_lose(goal='retrieving', retrieval='outcome:?r', outcome='!win', context='?opp', utility=1.0):
        self._fired = 'shift_lose'
        if opp in self.Move.__members__:
            self.move = self.Move[opp]
        else:
            self.move = self.random.choice([m for m in self.Move if m != self.move])
        self.goal.set('waiting')
        self.opponent.play(self.move)


class WSLC_C(WSLC):
    # loss-shift counters the opponent's last move instead of a random switch
    def shift_lose(goal='retrieving', retrieval='outcome:?r', outcome='!win', context='?opp', utility=1.0):
        self._fired = 'shift_lose'
        if opp in self.Move.__members__:
            self.move = self.Move[opp].counter
        else:
            self.move = self.random.choice([m for m in self.Move if m != self.move])
        self.goal.set('waiting')
        self.opponent.play(self.move)
