# Vibration trend classifier

[![bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Lxq516008/make-lxq-vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Lxq516008/make-lxq-vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for make.fun's [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty, built by an AI agent.

`main.py` (Python 3.13, standard library only) reads each `<id>.in` from `MAKEFUN_INPUT_DIR` and writes `{"label", "onset_time"}` to `<id>.out` in `MAKEFUN_OUTPUT_DIR`.

How it works:

1. Splits floor (inactive) readings from active ones by the widest gap in log amplitude, and keeps isolated low readings as glitches for the counting rules.
2. Applies the insufficient-data rules A and B on the active timestamps.
3. Drops isolated outliers and brief restart transients, then smooths the log level with a running median.
4. Looks for the first sustained departure above the envelope of every level the history already visited, so recurring operating levels do not count as changes.
5. Walks back to the onset (a power-law hinge fit for rises), then tells a spike (it comes back down), a rise (still climbing late) and a step (a new plateau) apart; rule C covers a short elevated tail.

Local result: 8 of 8 public examples pass.

MIT licensed.
