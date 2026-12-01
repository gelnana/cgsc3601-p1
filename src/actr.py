from collections import deque
from dataclasses import dataclass
import math

from python_actr import *
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from rps import Dyad, Move


class Agent(ACTR):
    # stores what opponent played as single value.
    # e.g. 'rock', 'paper', 'scissors', or 'none'
    vision = Buffer()

    # vision but persistent, doesn't get flushed.
    # used in recall cases, where opponent previous 
    # move needs to readily accessed.
    context = Buffer()
    
    # holds results of declative memory queries, matched in agents of select strategies
    # matched on `move:rock/paper/scissors`, `outcome:win/!win`, or `opponent:rock/paper/scissors`
    retrieval = Buffer()

    # ground-truth win/lose/draw of the last completed trial
    outcome = Buffer()

    # state machine for controlling agent action:
    # - waiting : idle, once stimuli detected in vision hands off to `retrieving`
    # - retrieving : seen opponent move, in process of making choice
    goal = Buffer()

    # declarative memory buffer, threshold set at -10 so agent always is able to retrieve *something*
    dm = Memory(retrieval, threshold=-10)
    
    # declarative memory parameters
    DMBaseLevel(dm)
    DMNoise(dm, noise=0.25)

    # production rule parameters
    # basically kept at default, but made available just in case
    production_time = 0.05
    production_time_sd = 0.01
    production_threshold = -20

    def __init__(self):
        super().__init__()
        self.vision.set('idle')
        self.Move = Move
        self.move = Move.rock
        self.goal.set('waiting')
        self._opponent_move = None
        self._decision_start = None
        self._fired = None

    def play(self, move):
        # marks when this trial's decision clock starts, for RT capture
        self._decision_start = self.now()
        # score before caching the new move
        self._store()
        self._opponent_move = move
        self.context.set(move)
        self.vision.set(move)

    def perceive(vision='!idle', goal='waiting'):
        self.vision.clear()
        self.dm.request('move:? outcome:?')
        self.goal.set('retrieving')

    def forget(goal='retrieving', retrieval=None):
        self.move = self.random.choice(list(self.Move))
        self.goal.set('waiting')
        self.opponent.play(self.move)

    def _reinforce(self, name, value, alpha=0.1):
        for p in self._productions:
            if p.name == name:
                p.base_utility += alpha * (value - p.base_utility)
                return

    def _store(self):
        # write results to decl. memory + outcome/reward signal
        if self._opponent_move in Move.__members__:
            outcome = self.move.outcome(Move[self._opponent_move])
            self.dm.add(f'move:{self.move.name} outcome:{outcome} opponent:{self._opponent_move}')
            self.outcome.set(outcome)
            if self._fired and outcome != 'draw':
                self._reinforce(self._fired, 1.0 if outcome == 'win' else -1.0)

    def flush(self):
        self._store()
        self._opponent_move = None


class DMReward(MemorySubModule):
    def __init__(self, memory, key='outcome', decay=None, **values):
        super().__init__(memory)
        self.key = key
        self.decay = decay
        self.values = values

    def activation(self, chunk):
        base = self.values.get(chunk.get(self.key), 0.0)
        if self.decay is not None and hasattr(chunk, 'creation'):
            age = max(self.now() - chunk.creation, 0.0)
            base *= math.exp(-self.decay * age)
        return base


def fresh_dm(noise=0.25, threshold=-10, associate_weight=0.0, associate_decay=0.5, baselevel_decay=0.5):
    dm = Memory(Agent.retrieval, threshold=threshold)
    DMBaseLevel(dm, decay=baselevel_decay)
    DMNoise(dm, noise=noise)
    DMAssociate(dm, Agent.context, weight=associate_weight, decay=associate_decay)
    return dm


def reshape(
    agent: Model,
    noise: float = None,
    reward: float = None,
    threshold: float = None,
    latency: float = None,
    decay: float = None,
    baselevel_decay: float = None,
) -> Model:
    for adaptor in agent.dm.adaptors:
        if noise is not None and isinstance(adaptor, DMNoise):
            adaptor.noise = noise
        if reward is not None and isinstance(adaptor, DMReward):
            adaptor.values = {
                # make sure reward signal matches expected sign
                key: math.copysign(reward, value) if value != 0 else 0.0
                for key, value in adaptor.values.items()
            }
        if decay is not None and isinstance(adaptor, DMReward):
            adaptor.decay = decay
        if baselevel_decay is not None and isinstance(adaptor, DMBaseLevel):
            adaptor.decay = baselevel_decay
    if threshold is not None:
        agent.dm.threshold = threshold
    if latency is not None:
        agent.dm.latency = latency
    return agent


@dataclass
class Fit:
    # paper: https://doi.org/10.48550/arXiv.2410.18055
    # worked example: https://github.com/UWCCDL/MLExACTR
    # grid search tuning - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    # paper suggests using Powell's method to find local minima
    # - but I don't understand it completely, and a simple grid should be just fine
    # for our purposes.
    # noise (7) × reward (7) = 49
    NOISE_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
    REWARD_GRID = (0.0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4)
    # declarative-memory timing params
    # threshold (3) × latency (3) × decay (3) × baselevel_decay (3) = 81
    THRESHOLD_GRID = (-10, -2, -0.5)
    LATENCY_GRID = (0.05, 0.5, 1.0)
    DECAY_GRID = (None, 0.5, 1.0)
    BASELEVEL_DECAY_GRID = (0.5, 1.0, 2.0)
    # total combinations for both runs = 49 + 81 = 130 combinations

    FIT_REPEATS = 25 # run X simulations per parameter pair
    FIT_STATS = ("win_stay_rate", "lose_stay_rate", "counter_rate", "mean_rt")

    LOG_LIK_CLIP = 5.0

    model_cls: type
    noise: float = 0.25
    reward: float = 0.2
    threshold: float = -10
    latency: float = 0.05
    decay: float = None
    ter: float = 0.0
    baselevel_decay: float = 0.5
    log_lik: float = -math.inf

    def __call__(self) -> Model:
        return reshape(
            self.model_cls(),
            noise=self.noise,
            reward=self.reward,
            threshold=self.threshold,
            latency=self.latency,
            decay=self.decay,
            baselevel_decay=self.baselevel_decay,
        )

    @classmethod
    def _score(cls, fit: "Fit", frame: pd.DataFrame, target) -> tuple[float, int]:
        from stats import Profile

        samples = Profile.sample(fit, frame, repeats=cls.FIT_REPEATS)
        log_lik, n_contrib = 0.0, 0

        # score how closely the simulated behaviors match the target behavior
        for stat in cls.FIT_STATS:
            target_value = getattr(target, stat)
            if pd.isna(target_value):
                continue

            # collect valid simulation results for this behavior
            values = np.array([getattr(s, stat) for s in samples])
            values = values[~np.isnan(values)]

            # skip if there isn't enough variance in the results to estimate a curve
            if len(values) < 2 or np.ptp(values) == 0:
                continue

            # estimate how likely the target value is given our simulated results
            density = gaussian_kde(values)(target_value)[0]
            if density <= 0:
                continue

            # sum up log-density (where tall hills = higher score)
            # use log so that tiny values don't multiply to 0
            density_clipped = np.clip(density, math.exp(-cls.LOG_LIK_CLIP), math.exp(cls.LOG_LIK_CLIP))
            contrib = math.log(density_clipped)
            log_lik += contrib
            n_contrib += 1
        return log_lik, n_contrib

    @classmethod
    def _with_ter(cls, fit: "Fit", frame: pd.DataFrame, target) -> float:
        # time for encoding & response (ter), added on top of simulated RT.
        target_rt = getattr(target, "mean_rt", None)
        if target_rt is None or pd.isna(target_rt):
            return 0.0
        raw_means = []
        for _ in range(cls.FIT_REPEATS):
            _, rts = actr_simulate(fit(), frame)
            raw_means.append(rts.mean())
        return max(0.0, target_rt - np.nanmean(raw_means))

    @classmethod
    def search(cls, model_cls: type, frame: pd.DataFrame, target) -> "Fit":
        best_fit = cls(model_cls)
        # noise/reward, fixing timing params
        for noise in cls.NOISE_GRID:
            for reward in cls.REWARD_GRID:
                fit = cls(model_cls, noise, reward)
                log_lik, n_contrib = cls._score(fit, frame, target)
                # select winner only when atleast one behaviour was scored.
                if n_contrib and log_lik > best_fit.log_lik:
                    fit.log_lik = log_lik
                    best_fit = fit

        # alternate to threshold/latency/decay/baselevel_decay, fixing noise/reward
        for threshold in cls.THRESHOLD_GRID:
            for latency in cls.LATENCY_GRID:
                for decay in cls.DECAY_GRID:
                    for baselevel_decay in cls.BASELEVEL_DECAY_GRID:
                        probe = cls(
                            model_cls, best_fit.noise, best_fit.reward, threshold, latency, decay,
                            baselevel_decay=baselevel_decay,
                        )
                        ter = cls._with_ter(probe, frame, target)
                        fit = cls(
                            model_cls, best_fit.noise, best_fit.reward, threshold, latency, decay, ter,
                            baselevel_decay,
                        )
                        log_lik, n_contrib = cls._score(fit, frame, target)
                        if n_contrib and log_lik > best_fit.log_lik:
                            fit.log_lik = log_lik
                            best_fit = fit
        return best_fit

    @classmethod
    def select(cls, model_classes, frame: pd.DataFrame, target) -> "Fit":
        # pick candidate model w/ greatest log likelihood of producing participant data 
        fits = [cls.search(model_cls, frame, target) for model_cls in model_classes]
        return max(fits, key=lambda fit: fit.log_lik)


class API(Model):
    def __init__(self, dyad: Dyad):
        super().__init__()
        self.history = []
        self.rt_log = []
        # load the opponent's (move, rt) pairs into a dequeue
        self._queue = deque(
            (Move(int(move)).name if pd.notna(move) else 'none', delay if pd.notna(delay) else 0.0)
            for move, delay in zip(dyad.partner_move, dyad.partner_rt)
        )

    def play(self, move):
        # elapsed time since the opponent's decision clock started 
        start = getattr(self.opponent, '_decision_start', None)
        self.rt_log.append(self.now() - start if start is not None else float('nan'))
        # write opponent move to log, then queue next
        self.history.append(move)
        self.emit_next()

    def emit_next(self):
        # replays the opponent's move w/ response time 
        if self._queue:
            move, delay = self._queue.popleft()
            yield delay
            self.opponent.play(move)


class Session(Model):
    def __init__(self, player: Model, opponent: Model):
        super().__init__()
        self.player = player
        self.opponent = opponent
        self.__pair__(self.player, self.opponent)
        # initialize queue using model w/ available next move
        for model in (player, opponent):
            emit_next = getattr(model, 'emit_next', None)
            if callable(emit_next):
                emit_next()

    def __pair__(self, player, opponent):
        player.opponent = opponent
        opponent.opponent = player


def actr_simulate(agent: Model, group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    dyad = Dyad(group)
    api = API(dyad)
    session = Session(agent, api)
    session.run()
    # clear & store the final turn's outcome to memory
    flush = getattr(agent, 'flush', None)
    if callable(flush):
        flush()
    # return log of model's actions + simulated decision times, aligned to original trial rows
    moves = pd.Series([move.value for move in api.history], index=dyad.self_move.index)
    rts = pd.Series(api.rt_log, index=dyad.self_move.index)
    return moves, rts
