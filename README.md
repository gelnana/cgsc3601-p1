# CGSC 3601 - "Rock, Paper, Scissors - Shoot! ACT-R Modelling of Player Choice in Rock, Paper, Scissors"

This project uses data from Moerel et al. (2025) to model Rock-Paper-Scissors players as ACT-R agents, fit against 3 common strategy heuristics from the literature:
- **WSLC** (Win-Stay-Lose-Shift) - repeat the last move after a win, switch after a loss
- **WCLS** (Win-Change-Lose-Stay) - switch after a win, repeat after a loss
- **WSLC** further splits into two sub-strategies by *how* a player shifts after a loss: 
  - **WSLC-Imitate** (copies the opponent's last move), and;
  - **WSLC-Counter** (plays the move that beats the opponent's last move)

## Installation & Usage

This assumes that you have Moerel's dataset from [OpenNeuro](https://openneuro.org/datasets/ds006761/versions/1.0.0) extracted and in path.

If you have the Nix package manager installed, you can run

```bash
nix develop . # enter the devShell
# or all in one
nix develop --command uv run python src/main.py -i <input_dir> -o <output_xlsx>
```
This project also has an `.envrc` set up for [direnv](https://direnv.net/), so running
```bash
direnv allow
```
will automatically enter you into the dev environment once you enter the folder.

In the dev environment, or if you have [uv](https://github.com/astral-sh/uv) installed - then just run
```bash
uv sync # install dependencies
uv run python src/main.py  # -i <input_dir> -o <output_xlsx>
```

## Results
![Correlational heatmap](figures/correlation_heatmap.png)
*Per-cohort correlation between ACT-R model predictions and participant behavior.*

![Move frequency](figures/move_frequency.png)
*Observed Rock/Paper/Scissors choice frequencies are close to uniform.*

![Significance vs effect size](figures/pvalue_vs_cramers_v.png)
*Players are flagged "outcome-dependent" when above the BNF adjuste threshold q = .05*

## Authors
- Chloe Bremner
- Joel D'elia
- Nhi Nguyen
- Jade Lainchbury

## Credits
- Dataset: Moerel, D., Grootswagers, T., Chin, J. L., Ciardo, F., Nijhuis, P., Quek, G. L., Smit, S. & Varlet, M. (2025). Neural decoding of competitive decision-making in Rock-Paper-Scissors. *Social Cognitive and Affective Neuroscience*, nsaf101. https://doi.org/10.1093/scan/nsaf101 ([dataset](https://doi.org/10.18112/openneuro.ds006761.v1.0.0))
- [thenixway](https://github.com/the-nix-way/dev-templates) for their Python dev template