/** Deterministic structured tables with default-collapsed long symbol lists, search, and public-first ordering. */
import { useMemo, useState } from 'react';
import type { DetailedSectionTable } from '../../api/wiki';

interface Props {
  kind: string;
  table: DetailedSectionTable;
  onSource?: (path: string, line?: number) => void;
  onSelectPage?: (pageId: string) => void;
}

const DEFAULT_COLLAPSE_ROWS = 6;

function parseStartLine(linesVal: unknown): number | undefined {
  const m = String(linesVal ?? '').match(/L(\d+)/);
  return m ? Number(m[1]) : undefined;
}

function symbolPriority(row: Record<string, unknown>): [number, number, string] {
  const name = String(row.symbol ?? '');
  const kind = String(row.kind ?? '').toLowerCase();
  const isPrivate = name.startsWith('_') ? 1 : 0;
  const kindRank = kind === 'class' ? 0 : kind === 'function' ? 1 : kind === 'method' ? 2 : 3;
  return [isPrivate, kindRank, name.toLowerCase()];
}

export function StructuredTables({ kind, table, onSource, onSelectPage }: Props) {
  const isSymbolTable = kind === 'symbols';
  const totalRows = table.rows?.length ?? 0;
  const shouldCollapse = isSymbolTable && totalRows > DEFAULT_COLLAPSE_ROWS;
  const [expanded, setExpanded] = useState(!shouldCollapse);
  const [query, setQuery] = useState('');

  const filteredRows = useMemo(() => {
    const rawRows = table.rows ?? [];
    const sorted = isSymbolTable
      ? [...rawRows].sort((a, b) => {
          const pa = symbolPriority(a);
          const pb = symbolPriority(b);
          if (pa[0] !== pb[0]) return pa[0] - pb[0];
          if (pa[1] !== pb[1]) return pa[1] - pb[1];
          return pa[2].localeCompare(pb[2]);
        })
      : rawRows;
    const needle = query.trim().toLowerCase();
    if (!needle) return sorted;
    return sorted.filter((row) =>
      table.columns.some((col) => String(row[col] ?? '').toLowerCase().includes(needle)),
    );
  }, [isSymbolTable, query, table.columns, table.rows]);

  if (!table.rows || totalRows === 0) return null;

  if (kind === 'related_topics') {
    return (
      <div className="wiki-v2-crosslinks">
        {table.rows.map((row, idx) => {
          const id = String(row.id ?? '');
          const title = String(row.title ?? id);
          return (
            <button
              key={`${id}-${idx}`}
              type="button"
              className="button button-ghost wiki-v2-link-pill"
              onClick={() => onSelectPage?.(id)}
            >
              → {title}
            </button>
          );
        })}
      </div>
    );
  }

  return (
    <div className="wiki-v2-table-block">
      {(shouldCollapse || totalRows > 8) && (
        <div className="wiki-v2-table-toolbar">
          <button
            type="button"
            className="button button-ghost wiki-v2-table-toggle"
            aria-expanded={expanded}
            onClick={() => setExpanded((prev) => !prev)}
          >
            {expanded ? 'Hide' : 'Show'} {totalRows} {isSymbolTable ? 'symbol(s)' : 'row(s)'}
          </button>
          {expanded && (
            <input
              type="search"
              className="input wiki-v2-table-search"
              placeholder={isSymbolTable ? 'Filter symbols or files…' : 'Filter rows…'}
              aria-label={isSymbolTable ? 'Filter symbols' : 'Filter table rows'}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          )}
        </div>
      )}

      {!expanded && isSymbolTable && (
        <p className="wiki-v2-table-preview">
          Public highlights:{' '}
          {filteredRows.slice(0, 5).map((r, i) => (
            <span key={i}>
              <code>{String(r.symbol ?? '')}</code>
              {i < Math.min(4, filteredRows.length - 1) ? ', ' : ''}
            </span>
          ))}
          {filteredRows.length > 5 ? ` +${filteredRows.length - 5} more` : ''}
        </p>
      )}

      {expanded && (
        <div className="wiki-v2-table-wrap">
          <table className="wiki-v2-table">
            <thead>
              <tr>
                {table.columns.map((col) => (
                  <th key={col}>{col.replace('_', ' ')}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((row, rIdx) => (
                <tr key={rIdx}>
                  {table.columns.map((col) => {
                    const raw = row[col];
                    if (col === 'path' || col === 'declared_in' || col === 'handler' || col === 'schema') {
                      const filePath = String(raw ?? '');
                      const line = parseStartLine(row.lines);
                      return (
                        <td key={col}>
                          <button
                            type="button"
                            className="wiki-file"
                            onClick={() => onSource?.(filePath, line)}
                          >
                            {filePath}
                          </button>
                        </td>
                      );
                    }
                    if (col === 'method') {
                      return <td key={col}><span className="wiki-method-pill">{String(raw ?? '')}</span></td>;
                    }
                    if (Array.isArray(raw)) {
                      return <td key={col}>{raw.join(', ')}</td>;
                    }
                    return <td key={col}>{String(raw ?? '')}</td>;
                  })}
                </tr>
              ))}
              {filteredRows.length === 0 && (
                <tr>
                  <td colSpan={table.columns.length} className="wiki-note">
                    No matching entries for “{query}”.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
