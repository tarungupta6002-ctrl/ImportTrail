/** Collapsible folder tree for Studio source files so duplicate filenames stay distinguishable. */
import { useEffect, useMemo, useState } from 'react';
import { ChevronDownIcon, ChevronRightIcon, FileCodeIcon, FolderIcon, FolderOpenIcon } from './Icons';

interface TreeNode {
  name: string;
  path: string;
  kind: 'dir' | 'file';
  children: TreeNode[];
  fileCount: number;
}

function normalizePath(raw: string): string {
  return raw.replace(/\\/g, '/');
}

function buildTree(paths: string[]): TreeNode[] {
  interface MutableDir {
    name: string;
    path: string;
    dirs: Map<string, MutableDir>;
    files: string[];
  }
  const root: MutableDir = { name: '', path: '', dirs: new Map(), files: [] };

  for (const original of paths) {
    const parts = normalizePath(original).split('/').filter(Boolean);
    if (parts.length === 0) continue;
    let cursor = root;
    for (let i = 0; i < parts.length - 1; i += 1) {
      const seg = parts[i];
      const nextPath = cursor.path ? `${cursor.path}/${seg}` : seg;
      let existing = cursor.dirs.get(seg);
      if (!existing) {
        existing = { name: seg, path: nextPath, dirs: new Map(), files: [] };
        cursor.dirs.set(seg, existing);
      }
      cursor = existing;
    }
    cursor.files.push(original);
  }

  function finalize(dir: MutableDir): TreeNode[] {
    const out: TreeNode[] = [];
    const sortedDirs = [...dir.dirs.values()].sort((a, b) => a.name.localeCompare(b.name));
    for (const child of sortedDirs) {
      const children = finalize(child);
      const fileCount = children.reduce((sum, node) => sum + (node.kind === 'file' ? 1 : node.fileCount), 0);
      out.push({ name: child.name, path: child.path, kind: 'dir', children, fileCount });
    }
    const sortedFiles = [...dir.files].sort((a, b) => a.localeCompare(b));
    for (const fullPath of sortedFiles) {
      const name = normalizePath(fullPath).split('/').pop() || fullPath;
      out.push({ name, path: fullPath, kind: 'file', children: [], fileCount: 1 });
    }
    return out;
  }

  return finalize(root);
}

function ancestorDirs(filePath: string): string[] {
  const parts = normalizePath(filePath).split('/').filter(Boolean);
  const dirs: string[] = [];
  for (let i = 0; i < parts.length - 1; i += 1) {
    dirs.push(parts.slice(0, i + 1).join('/'));
  }
  return dirs;
}

function collectDefaultExpanded(nodes: TreeNode[], totalFiles: number): Set<string> {
  const expanded = new Set<string>();
  const maxAutoDepth = totalFiles <= 40 ? 6 : 1;
  function walk(items: TreeNode[], depth: number) {
    if (depth >= maxAutoDepth) return;
    for (const node of items) {
      if (node.kind === 'dir') {
        expanded.add(node.path);
        walk(node.children, depth + 1);
      }
    }
  }
  walk(nodes, 0);
  return expanded;
}

export function SourceTree({
  files,
  selectedId,
  onSelect,
}: {
  files: string[];
  selectedId?: string | null;
  onSelect: (path: string) => void;
}) {
  const tree = useMemo(() => buildTree(files), [files]);
  const [expanded, setExpanded] = useState<Set<string>>(() => collectDefaultExpanded(tree, files.length));

  // Reset default expansion when a different repository is loaded.
  useEffect(() => {
    setExpanded(collectDefaultExpanded(tree, files.length));
  }, [tree, files.length]);

  // Auto-expand ancestor folders whenever a file is selected from the graph, search, or wiki.
  useEffect(() => {
    if (!selectedId) return;
    const dirs = ancestorDirs(selectedId);
    if (dirs.length === 0) return;
    setExpanded((prev) => {
      if (dirs.every((dir) => prev.has(dir))) return prev;
      const next = new Set(prev);
      for (const dir of dirs) next.add(dir);
      return next;
    });
  }, [selectedId]);

  const toggleDir = (dirPath: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(dirPath)) next.delete(dirPath);
      else next.add(dirPath);
      return next;
    });
  };

  function renderNodes(nodes: TreeNode[], depth: number) {
    return nodes.map((node) => {
      if (node.kind === 'dir') {
        const isOpen = expanded.has(node.path);
        return (
          <div key={node.path} className="source-tree-group" role="treeitem" aria-expanded={isOpen}>
            <button
              type="button"
              className="source-tree-dir"
              style={{ paddingLeft: `${0.45 + depth * 0.72}rem` }}
              title={node.path}
              aria-expanded={isOpen}
              onClick={() => toggleDir(node.path)}
            >
              {isOpen
                ? <ChevronDownIcon width={12} height={12} className="source-tree-chevron" />
                : <ChevronRightIcon width={12} height={12} className="source-tree-chevron" />}
              {isOpen
                ? <FolderOpenIcon width={13} height={13} className="source-tree-folder" />
                : <FolderIcon width={13} height={13} className="source-tree-folder" />}
              <span className="source-tree-label">{node.name}</span>
              <span className="source-tree-count" aria-hidden="true">{node.fileCount}</span>
            </button>
            {isOpen && node.children.length > 0 && (
              <div role="group">{renderNodes(node.children, depth + 1)}</div>
            )}
          </div>
        );
      }
      const isSelected = selectedId === node.path;
      return (
        <button
          key={node.path}
          type="button"
          role="treeitem"
          aria-selected={isSelected}
          aria-current={isSelected ? 'true' : undefined}
          title={node.path}
          className={isSelected ? 'source-tree-file active' : 'source-tree-file'}
          style={{ paddingLeft: `${1.3 + depth * 0.72}rem` }}
          onClick={() => onSelect(node.path)}
        >
          <FileCodeIcon width={12} height={12} className="source-tree-file-icon" />
          <span className="source-tree-label">{node.name}</span>
        </button>
      );
    });
  }

  return (
    <div className="source-list source-tree" role="tree" aria-label="Source folder tree">
      {renderNodes(tree, 0)}
    </div>
  );
}
