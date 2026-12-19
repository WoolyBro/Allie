// snooping_demo.qs -- three ways to peek at a test set. None compiles.
//
//   allie check examples/snooping_demo.qs
//
// Each is a classic way a backtest's out-of-sample result stops being
// out of sample: choosing among candidates by their test results,
// evaluating more than once, and reading the test bars through the
// series they came from.

let ACME = load("examples/data/ACME.csv");

strategy Trend(p: PriceSeries) {
    when SMA(p.close, 20) crosses_above SMA(p.close, 60): buy();
    when SMA(p.close, 20) crosses_below SMA(p.close, 60): sell();
}

split ACME at 0.7 into train, test;

// 1. A sweep that evaluates every candidate on the test set.
for let i: Int = 0; i < 3; i = i + 1 {
    backtest Trend on test;
}

// 2. A second evaluation.
backtest Trend on test;

// 3. The test bars, read through the series that was split.
print(mean(ACME.close));
