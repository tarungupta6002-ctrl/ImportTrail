/** Safe, dependency-free JS/TS syntax highlighter rendered as plain React nodes. */
import type { ReactNode } from 'react';

const TOKEN = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|`(?:\\[\s\S]|[^`])*`|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:import|export|from|const|let|var|function|return|if|else|for|while|switch|case|break|continue|async|await|try|catch|finally|throw|new|class|extends|implements|interface|type|enum|default|as|in|of|typeof|instanceof|true|false|null|undefined|void|require)\b|\b\d+(?:\.\d+)?\b)/g;

const KEYWORDS = new Set([
  'import', 'export', 'from', 'const', 'let', 'var', 'function', 'return', 'if', 'else',
  'for', 'while', 'switch', 'case', 'break', 'continue', 'async', 'await', 'try', 'catch',
  'finally', 'throw', 'new', 'class', 'extends', 'implements', 'interface', 'type', 'enum',
  'default', 'as', 'in', 'of', 'typeof', 'instanceof', 'true', 'false', 'null', 'undefined',
  'void', 'require',
]);

function classify(token: string): string {
  if (token.startsWith('//') || token.startsWith('/*')) return 'tok-comment';
  if (token.startsWith('"') || token.startsWith("'") || token.startsWith('`')) return 'tok-string';
  if (KEYWORDS.has(token)) return 'tok-keyword';
  return 'tok-number';
}

export function CodeSnippet({ code }: { code: string }) {
  const parts: ReactNode[] = [];
  let cursor = 0;
  let index = 0;
  for (const match of code.matchAll(TOKEN)) {
    const start = match.index ?? 0;
    if (start > cursor) parts.push(code.slice(cursor, start));
    const token = match[0];
    parts.push(<span key={index} className={classify(token)}>{token}</span>);
    cursor = start + token.length;
    index += 1;
  }
  if (cursor < code.length) parts.push(code.slice(cursor));
  return <pre><code>{parts}</code></pre>;
}
