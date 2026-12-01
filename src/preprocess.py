from pathlib import Path
import re
import pandas as pd


class Processor:
    PLAYERS = ("player1", "player2")
    INVALID = {"resp": 0, "rt": 100} # no or timed out response
    INDEX_COLS = ["session", "trial_num"]

    def __init__(self, raw_dir: Path) -> None:
        self.raw_dir = Path(raw_dir)

    def load(self) -> pd.DataFrame:
        files = sorted(self.raw_dir.rglob("*.tsv"))
        if not files:
            raise FileNotFoundError(f"no .tsv files found in {self.raw_dir} :( ")

        # normalize separators via as_posix(), for compatability
        frames = [
            pd.read_csv(f, sep="\t").assign(
                session=re.search(r"sub-[^/\\]+", f.as_posix()).group(0)
            )
            for f in files
        ]
        return pd.concat(frames, ignore_index=True).set_index(self.INDEX_COLS).sort_index()

    def _mask(self, df: pd.DataFrame, player: str, role: str) -> dict[str, pd.Series]:
        # replace invalid values with NaN
        return {
            f"{role}_{col}": df[f"{player}_{col}"].mask(df[f"{player}_{col}"] == bad)
            for col, bad in self.INVALID.items()
        }

    def run(self, out_path: Path) -> pd.DataFrame:
        sessions = self.load()

        # build one perspective per player 
        dyads = pd.concat(
            [
                pd.DataFrame(
                    {**self._mask(sessions, a, "self"), **self._mask(sessions, p, "partner")},
                    index=sessions.index,
                )
                for a, p in zip(self.PLAYERS, reversed(self.PLAYERS))
            ],
            keys=self.PLAYERS,
            names=["player", *sessions.index.names],
        ).sort_index()

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dyads.to_excel(out_path, index=True)
        return dyads