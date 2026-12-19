// portfolio.qs -- one strategy, three assets, one account.
//
// `Trend` takes the series it trades as a parameter, so its conditions
// are worked out separately for each asset, on that asset's own bars.
// The portfolio holds each asset at its weight, and rebalances back to
// those weights on the first trading day of each month.
//
// The data is synthetic (scripts/make_synthetic_data.py). CORE lists a
// month after the others and misses a few days: on a date an asset has
// no bar, its conditions are false, its orders wait, and its position is
// valued at its last close -- the documented policy for missing bars.
//
//   allie run examples/portfolio.qs
//   allie run examples/portfolio.qs --verify    # all three backends must agree

let ACME = load("examples/data/ACME.csv");
let BOLT = load("examples/data/BOLT.csv");
let CORE = load("examples/data/CORE.csv");

strategy Trend(p: PriceSeries) {
    when SMA(p.close, 20) crosses_above SMA(p.close, 60): buy();
    when SMA(p.close, 20) crosses_below SMA(p.close, 60): sell();
}

// Equal weights: a third each.
backtest Trend on [ACME, BOLT, CORE] weights equal rebalance monthly;

// Weights of your own; what's left (here 10%) stays in cash.
let r = backtest Trend on [ACME, BOLT, CORE] weights [0.5, 0.25, 0.15]
    rebalance never with commission: 0.001;
print(r.sharpe);
