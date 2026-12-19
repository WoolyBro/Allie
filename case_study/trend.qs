// The corrected strategy: long while the close is above its trailing
// 20-bar average, flat otherwise. Orders fill at the next bar's open and
// pay 5 bps of slippage, the engine's defaults. Prints, per symbol, its
// name, the strategy's Sharpe ratio and CAGR, and buy-and-hold's return.
func trend(name: String, p: PriceSeries) -> Int {
    let c: Series[Float] = p.close;
    let average: Series[Float] = SMA(c, 20);
    strategy Trend {
        when c crosses_above average: buy();
        when c crosses_below average: sell();
    }
    let r = backtest Trend on p from 0 to len(c);
    print(name);
    print(r.sharpe);
    print(r.cagr);
    print(r.buy_hold_return);
    return 0;
}

let done: Int =
    trend("AAPL", load("data/AAPL.csv")) + trend("MSFT", load("data/MSFT.csv"))
    + trend("AMZN", load("data/AMZN.csv")) + trend("GOOGL", load("data/GOOGL.csv"))
    + trend("NVDA", load("data/NVDA.csv")) + trend("JPM", load("data/JPM.csv"))
    + trend("JNJ", load("data/JNJ.csv")) + trend("XOM", load("data/XOM.csv"))
    + trend("PG", load("data/PG.csv")) + trend("WMT", load("data/WMT.csv"));
