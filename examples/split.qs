// split.qs -- a sealed test set: peeking at it is a compile error.
//
// Choose a moving-average window on the training part (the first 70% of
// the bars), then evaluate the chosen strategy, once, on the rest. The
// test set can be backtested exactly once, unconditionally, after
// everything is chosen. Anything else -- printing it, sweeping over it,
// evaluating it twice, or reading ACME again after the split -- is
// rejected before the program runs: see examples/snooping_demo.qs.
//
// The window is chosen from backtest results on the training part.
// Trading that window on the training part would be look-ahead (the
// results cover every training bar); on the test set it isn't, because
// every training bar comes before every test bar. The analysis knows
// the difference.
//
//   allie run examples/split.qs
//   allie run examples/split.qs --verify    # all three backends must agree

let ACME = load("examples/data/ACME.csv");

let slow: Int = 60;
strategy Trend(p: PriceSeries) {
    when SMA(p.close, 20) crosses_above SMA(p.close, slow): buy();
    when SMA(p.close, 20) crosses_below SMA(p.close, slow): sell();
}

split ACME at 0.7 into train, test;

// The sweep, on the training part only.
let best: Float = 0.0 - 1000.0;
let chosen: Int = 60;
for let w: Int = 40; w <= 120; w = w + 20 {
    slow = w;
    let r = backtest Trend on train;
    if r.sharpe > best {
        best = r.sharpe;
        chosen = w;
    }
}
print("chosen slow window, and its Sharpe on the training part:");
print(chosen);
print(best);

// The final evaluation: once, on bars the choice never saw.
slow = chosen;
backtest Trend on test;
