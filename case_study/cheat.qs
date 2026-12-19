// The tutorial bug, written in Allie: a 21-bar moving average centred on
// each bar. A centred window reads 10 bars that haven't happened yet --
// it is the trailing 21-bar average shifted back by 10. Allie refuses to
// compile a trade decided on it. (scripts/case_study.py checks this
// file and quotes the error in docs/case-study.md.)
let AAPL = load("data/AAPL.csv");
let c: Series[Float] = AAPL.close;
let centred: Series[Float] = shift(SMA(c, 21), -10);

strategy CentredTrend {
    when c crosses_above centred: buy();
    when c crosses_below centred: sell();
}
backtest CentredTrend on AAPL from 0 to len(c);
