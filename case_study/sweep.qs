// The luck: try 16 pairs of moving-average windows on every symbol --
// fast 5, 10, 20 or 40 bars; slow 50, 100, 150 or 200 -- keep the best,
// and ask whether it is real once all the tries are counted.
let sharpes: Series[Float] = [];
let pvalues: Series[Float] = [];
let best_sharpe: Float = 0.0 - 1000.0;
let best_returns: Series[Float] = [];
let best_name: String = "";
let best_fast: Int = 0;
let best_slow: Int = 0;

func sweep(name: String, p: PriceSeries) -> Int {
    let c: Series[Float] = p.close;
    for let f: Int = 5; f <= 40; f = f * 2 {
        for let s: Int = 50; s <= 200; s = s + 50 {
            let fast: Series[Float] = SMA(c, f);
            let slow: Series[Float] = SMA(c, s);
            strategy Cross {
                when fast crosses_above slow: buy();
                when fast crosses_below slow: sell();
            }
            let r = backtest Cross on p from 0 to len(c);
            sharpes = append(sharpes, r.sharpe);
            // Is this strategy's timing luck? (Its own positions, shifted.)
            pvalues = append(pvalues, backtest_pvalue(r));
            if r.sharpe > best_sharpe {
                best_sharpe = r.sharpe;
                best_returns = r.returns;
                best_name = name;
                best_fast = f;
                best_slow = s;
            }
        }
    }
    return 0;
}

let done: Int =
    sweep("AAPL", load("data/AAPL.csv")) + sweep("MSFT", load("data/MSFT.csv"))
    + sweep("AMZN", load("data/AMZN.csv")) + sweep("GOOGL", load("data/GOOGL.csv"))
    + sweep("NVDA", load("data/NVDA.csv")) + sweep("JPM", load("data/JPM.csv"))
    + sweep("JNJ", load("data/JNJ.csv")) + sweep("XOM", load("data/XOM.csv"))
    + sweep("PG", load("data/PG.csv")) + sweep("WMT", load("data/WMT.csv"));

print("trials");
print(len(sharpes));
print("best");
print(best_name);
print(best_fast);
print(best_slow);
print(best_sharpe);
print("chance its true Sharpe is above 0, alone");
print(probabilistic_sharpe(best_returns, 0.0, 252));
print("the same, deflated for the number of trials");
print(deflated_sharpe(best_returns, sharpes, 252));
print("timing p-values below 0.05: raw, after Holm, after Benjamini-Hochberg");
print(count(pvalues < 0.05));
print(count(holm(pvalues, 0.05)));
print(count(benjamini_hochberg(pvalues, 0.05)));
