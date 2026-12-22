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

function highlightTokens(code: string): ReactNode[] {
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
  return parts;
}

export function CodeSnippet({
  code,
  startLine,
  highlightLines,
}: {
  code: string;
  startLine?: number;
  highlightLines?: number[];
}) {
  if (startLine === undefined && (!highlightLines || highlightLines.length === 0)) {
    return <pre><code>{highlightTokens(code)}</code></pre>;
  }
  const highlighted = new Set(highlightLines ?? []);
  const lines = code.split(/\r?\n/);
  const base = startLine ?? 1;
  // Keep line numbers in a sibling gutter outside <code> so copy-paste yields pure source code.
  return (
    <pre className="code-snippet-lines">
      {startLine !== undefined && (
        <span className="code-line-gutter" aria-hidden="true">
          {lines.map((_, idx) => {
            const lineNumber = base + idx;
            return (
              <span
                key={idx}
                className={highlighted.has(lineNumber) ? 'code-line-no code-line-no-match' : 'code-line-no'}
              >
                {lineNumber}
              </span>
            );
          })}
        </span>
      )}
      <code>
        {lines.map((line, idx) => {
          const lineNumber = base + idx;
          const active = highlighted.has(lineNumber);
          return (
            <span
              key={idx}
              className={active ? 'code-line code-line-match' : 'code-line'}
              data-line={lineNumber}
            >
              {highlightTokens(line)}
              {idx < lines.length - 1 ? '\n' : ''}
            </span>
          );
        })}
      </code>
    </pre>
  );
}
