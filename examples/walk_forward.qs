// walk_forward.qs -- choose, test, move forward, repeat.
//
// One train/test split gives one out-of-sample number. Walk-forward
// gives several: the bars are cut into 5 blocks, and for each of the
// last 4 the window is chosen on every bar before it (the training
// part grows each fold) and then evaluated on it. The body runs once
// per fold and must evaluate on `test` exactly once.
//
// At the end, every test window is stitched into one out-of-sample
// equity curve: each of its bars was traded by a strategy chosen without
// seeing it. That curve, not the best training Sharpe, is the honest
// estimate.
//
//   allie run examples/walk_forward.qs
//   allie run examples/walk_forward.qs --verify    # all three backends must agree

let BOLT = load("examples/data/BOLT.csv");

let slow: Int = 60;
strategy Trend(p: PriceSeries) {
    when SMA(p.close, 10) crosses_above SMA(p.close, slow): buy();
    when SMA(p.close, 10) crosses_below SMA(p.close, slow): sell();
}

walk_forward BOLT folds 4 into train, test {
    let best: Float = 0.0 - 1000.0;
    let chosen: Int = 60;
    for let w: Int = 30; w <= 90; w = w + 30 {
        slow = w;
        let r = backtest Trend on train;
        if r.sharpe > best {
            best = r.sharpe;
            chosen = w;
        }
    }
    slow = chosen;
    let result = backtest Trend on test;
    print(chosen);
}
