/** Deterministic structured tables for API routes, symbols, schema entities, and cross-links. */
import type { DetailedSectionTable } from '../../api/wiki';

interface Props {
  kind: string;
  table: DetailedSectionTable;
  onSource?: (path: string, line?: number) => void;
  onSelectPage?: (pageId: string) => void;
}

function parseStartLine(linesVal: unknown): number | undefined {
  const m = String(linesVal ?? '').match(/L(\d+)/);
  return m ? Number(m[1]) : undefined;
}

export function StructuredTables({ kind, table, onSource, onSelectPage }: Props) {
  if (!table.rows || table.rows.length === 0) return null;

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
          {table.rows.map((row, rIdx) => (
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
        </tbody>
      </table>
    </div>
  );
}
