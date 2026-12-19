// Syntax highlighting for Allie, as a CodeMirror stream language. The word
// lists come from words.json, which build.py reads from the compiler's own
// tables, so a new keyword or builtin is highlighted without touching this.
import { StreamLanguage } from "@codemirror/language";

export function allieLanguage(words) {
  const keywords = new Set(words.keywords);
  const types = new Set(words.types);
  const builtins = new Set(words.builtins);

  return StreamLanguage.define({
    name: "allie",
    startState: () => ({ commentDepth: 0 }),
    token(stream, state) {
      if (state.commentDepth > 0) return blockComment(stream, state);
      if (stream.eatSpace()) return null;
      if (stream.match("//")) {
        stream.skipToEnd();
        return "comment";
      }
      if (stream.match("/*")) {
        state.commentDepth = 1;
        return blockComment(stream, state);
      }
      if (stream.match(/^"(?:[^"\\]|\\.)*"?/)) return "string";
      if (stream.match(/^\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?/)) return "number";
      if (stream.match(/^[A-Za-z_]\w*/)) {
        const word = stream.current();
        if (keywords.has(word)) return "keyword";
        if (types.has(word)) return "type";
        if (builtins.has(word)) return "builtin";
        return "variable";
      }
      stream.next();
      return null;
    },
    languageData: { commentTokens: { line: "//", block: { open: "/*", close: "*/" } } },
  });
}

// Block comments nest in Allie, so count them.
function blockComment(stream, state) {
  while (!stream.eol()) {
    if (stream.match("/*")) state.commentDepth += 1;
    else if (stream.match("*/")) {
      state.commentDepth -= 1;
      if (state.commentDepth === 0) break;
    } else stream.next();
  }
  return "comment";
}
