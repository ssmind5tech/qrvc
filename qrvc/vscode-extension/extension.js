// qrvc VS Code extension: a thin wrapper around the `qrvc` CLI (python -m qrvc ... --json).
'use strict';

const vscode = require('vscode');
const cp = require('child_process');
const path = require('path');

const SCHEME = 'qrvc-out';
let diagnostics;
let statusItem;
let output;
const previews = new Map(); // preview uri string -> { source: uri string, emit }
const previewEmitter = new vscode.EventEmitter();
const debounceTimers = new Map();

function cfg() {
  return vscode.workspace.getConfiguration('qrvc');
}

function cwdFor(doc) {
  const ws = doc && vscode.workspace.getWorkspaceFolder(doc.uri);
  if (ws) return ws.uri.fsPath;
  if (doc && doc.uri.scheme === 'file') return path.dirname(doc.uri.fsPath);
  return undefined;
}

/** Run `python -m qrvc <args>` with `input` on stdin; resolves to { code, stdout, stderr }. */
function runQrvc(args, input, cwd) {
  return new Promise((resolve, reject) => {
    const py = cfg().get('pythonPath') || 'python3';
    let child;
    try {
      child = cp.spawn(py, ['-m', 'qrvc', ...args], { cwd });
    } catch (e) {
      reject(e);
      return;
    }
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (d) => (stdout += d));
    child.stderr.on('data', (d) => (stderr += d));
    child.on('error', reject);
    child.on('close', (code) => resolve({ code, stdout, stderr }));
    if (input !== undefined) child.stdin.end(input);
    else child.stdin.end();
  });
}

function explainFailure(res) {
  if (/No module named qrvc/.test(res.stderr)) {
    return 'qrvc is not installed for the configured Python. Run "pip install qrvc" (or "pip install -e ." in the qrvc repo), or set qrvc.pythonPath.';
  }
  return (res.stderr || res.stdout || `qrvc exited with code ${res.code}`).trim();
}

function parseJson(res) {
  try {
    return JSON.parse(res.stdout);
  } catch (e) {
    throw new Error(explainFailure(res));
  }
}

function commonArgs(doc) {
  const name = doc.uri.scheme === 'file' ? path.basename(doc.uri.fsPath) : 'untitled.qasm';
  return ['-', '--filename', name, '-t', cfg().get('target') || 'rvq-ref',
    '-O', String(cfg().get('optimizationLevel') ?? 1), '--json'];
}

function toDiagnostics(doc, list) {
  return (list || []).map((d) => {
    const line = Math.max((d.line || 1) - 1, 0);
    const col = Math.max((d.col || 1) - 1, 0);
    const lineText = line < doc.lineCount ? doc.lineAt(line).text : '';
    const m = /^[A-Za-z_0-9]+/.exec(lineText.slice(col));
    const end = col + (m ? m[0].length : 1);
    const diag = new vscode.Diagnostic(
      new vscode.Range(line, col, line, Math.max(end, col + 1)),
      d.message,
      d.severity === 'warning' ? vscode.DiagnosticSeverity.Warning : vscode.DiagnosticSeverity.Error
    );
    diag.source = 'qrvc';
    return diag;
  });
}

async function refreshDiagnostics(doc) {
  if (!doc || doc.languageId !== 'openqasm') return;
  try {
    const res = await runQrvc(['compile', ...commonArgs(doc), '--emit', 'hex'], doc.getText(), cwdFor(doc));
    const data = parseJson(res);
    diagnostics.set(doc.uri, toDiagnostics(doc, data.diagnostics));
  } catch (e) {
    diagnostics.set(doc.uri, []);
    output.appendLine(`[diagnostics] ${e.message}`);
  }
}

function scheduleDiagnostics(doc) {
  if (!cfg().get('liveDiagnostics') || doc.languageId !== 'openqasm') return;
  const key = doc.uri.toString();
  clearTimeout(debounceTimers.get(key));
  debounceTimers.set(key, setTimeout(() => refreshDiagnostics(doc), 400));
}

function activeQasm() {
  const ed = vscode.window.activeTextEditor;
  if (ed && ed.document.languageId === 'openqasm') return ed.document;
  vscode.window.showWarningMessage('qrvc: open an OpenQASM (.qasm) file first.');
  return undefined;
}

// ---- compiled-output preview (virtual read-only documents that follow the source)

class PreviewProvider {
  constructor() {
    this.onDidChange = previewEmitter.event;
  }
  async provideTextDocumentContent(uri) {
    const info = previews.get(uri.toString());
    if (!info) return '';
    const doc = vscode.workspace.textDocuments.find((d) => d.uri.toString() === info.source);
    if (!doc) return '# source document is closed';
    const res = await runQrvc(['compile', ...commonArgs(doc), '--emit', info.emit], doc.getText(), cwdFor(doc));
    let data;
    try {
      data = parseJson(res);
    } catch (e) {
      return `# qrvc failed:\n# ${e.message.replace(/\n/g, '\n# ')}\n`;
    }
    diagnostics.set(doc.uri, toDiagnostics(doc, data.diagnostics));
    if (!data.ok) {
      return '# compilation failed - see the Problems panel\n' +
        data.diagnostics.map((d) => `# line ${d.line}:${d.col}: ${d.message}`).join('\n') + '\n';
    }
    const s = data.stats;
    const header = `# ${s.qubits} qubits | ${s.source_ops} source ops -> ${s.native_ops} native ops -> ` +
      `${s.instructions} instructions (${s.quantum_instructions} quantum) | ${s.text_bytes} B text + ${s.data_bytes} B data\n`;
    return header + data.output;
  }
}

async function openPreview(emit) {
  const doc = activeQasm();
  if (!doc) return;
  const base = path.basename(doc.uri.path, path.extname(doc.uri.path)) || 'untitled';
  const target = path.basename(cfg().get('target') || 'rvq-ref', '.toml');
  const ext = emit === 'gas' ? 's' : 'lst';
  const uri = vscode.Uri.parse(`${SCHEME}:/${base}.${target}.${ext}?${encodeURIComponent(doc.uri.toString())}`);
  previews.set(uri.toString(), { source: doc.uri.toString(), emit });
  const out = await vscode.workspace.openTextDocument(uri);
  previewEmitter.fire(uri);
  await vscode.window.showTextDocument(out, { viewColumn: vscode.ViewColumn.Beside, preserveFocus: true, preview: false });
}

function refreshPreviewsFor(doc) {
  for (const [u, info] of previews) {
    if (info.source === doc.uri.toString()) previewEmitter.fire(vscode.Uri.parse(u));
  }
}

// ---- commands

async function cmdVerify() {
  const doc = activeQasm();
  if (!doc) return;
  await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title: 'qrvc: verifying...' }, async () => {
    try {
      const shots = String(cfg().get('shots') || 1024);
      const res = await runQrvc(['verify', ...commonArgs(doc), '--shots', shots], doc.getText(), cwdFor(doc));
      const data = parseJson(res);
      diagnostics.set(doc.uri, toDiagnostics(doc, data.diagnostics));
      if (data.method === undefined) {
        vscode.window.showErrorMessage('qrvc: compilation failed - see the Problems panel.');
        return;
      }
      output.clear();
      output.appendLine(`qrvc verify - target ${cfg().get('target')}`);
      output.appendLine(`method:   ${data.method}`);
      if (data.fidelity !== null) output.appendLine(`fidelity: ${data.fidelity.toFixed(12)}`);
      if (data.mapping_ok !== null) output.appendLine(`mapping:  ${data.mapping_ok ? 'identical' : 'DIFFERS'} (measurement -> classical bit)`);
      output.appendLine(`TVD:      ${data.tvd.toFixed(4)} (threshold ${data.threshold.toFixed(4)}` +
        (data.sampling_conclusive ? ')' : ', informational: too many outcomes for this shot count)'));
      const tot = Object.values(data.emulated).reduce((a, b) => a + b, 0) || 1;
      const keys = [...new Set([...Object.keys(data.reference), ...Object.keys(data.emulated)])].sort();
      output.appendLine('\n   outcome   reference   emulated');
      for (const k of keys.slice(0, 64)) {
        output.appendLine(`${(k || '-').padStart(10)}   ${(data.reference[k] || 0).toFixed(4).padStart(9)}   ${((data.emulated[k] || 0) / tot).toFixed(4).padStart(8)}`);
      }
      output.show(true);
      if (data.ok) vscode.window.showInformationMessage('qrvc: verification PASSED - the compiled program matches the source circuit.');
      else vscode.window.showErrorMessage('qrvc: verification FAILED - see the qrvc output channel.');
    } catch (e) {
      vscode.window.showErrorMessage(`qrvc: ${e.message}`);
    }
  });
}

async function cmdRun() {
  const doc = activeQasm();
  if (!doc) return;
  try {
    const shots = String(cfg().get('shots') || 1024);
    const res = await runQrvc(['run', ...commonArgs(doc), '--shots', shots], doc.getText(), cwdFor(doc));
    const data = parseJson(res);
    diagnostics.set(doc.uri, toDiagnostics(doc, data.diagnostics));
    if (!data.ok) {
      vscode.window.showErrorMessage('qrvc: ' + (data.diagnostics[0] || {}).message);
      return;
    }
    output.clear();
    output.appendLine(`qrvc run - ${shots} shots on the emulated ${cfg().get('target')} core`);
    const entries = Object.entries(data.counts).sort((a, b) => b[1] - a[1]);
    const max = entries.length ? entries[0][1] : 1;
    for (const [k, v] of entries.slice(0, 64)) {
      output.appendLine(`${(k || '-').padStart(10)}  ${String(v).padStart(6)}  ${'#'.repeat(Math.round((40 * v) / max))}`);
    }
    output.show(true);
  } catch (e) {
    vscode.window.showErrorMessage(`qrvc: ${e.message}`);
  }
}

async function cmdSelectTarget() {
  let items = [];
  try {
    const res = await runQrvc(['targets', '--json'], undefined, cwdFor(vscode.window.activeTextEditor?.document));
    items = JSON.parse(res.stdout).map((t) => ({
      label: t.name,
      description: `[${t.codegen}]`,
      detail: t.description + (t.placeholder_ids.length ? ` (placeholder IDs: ${t.placeholder_ids.join(', ')})` : ''),
    }));
  } catch (e) {
    vscode.window.showErrorMessage(`qrvc: ${e.message}`);
    return;
  }
  items.push({ label: '$(folder-opened) Browse for a .toml target description...', browse: true });
  const pick = await vscode.window.showQuickPick(items, { placeHolder: `Current target: ${cfg().get('target')}` });
  if (!pick) return;
  let value = pick.label;
  if (pick.browse) {
    const f = await vscode.window.showOpenDialog({ filters: { 'Target description': ['toml'] }, canSelectMany: false });
    if (!f || !f.length) return;
    value = f[0].fsPath;
  }
  const scope = vscode.workspace.workspaceFolders ? vscode.ConfigurationTarget.Workspace : vscode.ConfigurationTarget.Global;
  await cfg().update('target', value, scope);
}

async function cmdSaveAssembly() {
  const doc = activeQasm();
  if (!doc) return;
  const res = await runQrvc(['compile', ...commonArgs(doc), '--emit', 'gas'], doc.getText(), cwdFor(doc));
  let data;
  try {
    data = parseJson(res);
  } catch (e) {
    vscode.window.showErrorMessage(`qrvc: ${e.message}`);
    return;
  }
  diagnostics.set(doc.uri, toDiagnostics(doc, data.diagnostics));
  if (!data.ok) {
    vscode.window.showErrorMessage('qrvc: compilation failed - see the Problems panel.');
    return;
  }
  const def = doc.uri.scheme === 'file' ? vscode.Uri.file(doc.uri.fsPath.replace(/\.qasm$/i, '') + '.s') : undefined;
  const dest = await vscode.window.showSaveDialog({ defaultUri: def, filters: { Assembly: ['s', 'S'] } });
  if (!dest) return;
  await vscode.workspace.fs.writeFile(dest, Buffer.from(data.output, 'utf8'));
  vscode.window.showInformationMessage(`qrvc: wrote ${path.basename(dest.fsPath)}`);
}

function updateStatus() {
  const ed = vscode.window.activeTextEditor;
  if (ed && ed.document.languageId === 'openqasm') {
    statusItem.text = `$(chip) qrvc: ${path.basename(cfg().get('target') || 'rvq-ref', '.toml')}`;
    statusItem.show();
  } else {
    statusItem.hide();
  }
}

function activate(context) {
  diagnostics = vscode.languages.createDiagnosticCollection('qrvc');
  output = vscode.window.createOutputChannel('qrvc');
  statusItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusItem.command = 'qrvc.selectTarget';
  statusItem.tooltip = 'qrvc compilation target (click to change)';

  context.subscriptions.push(
    diagnostics, output, statusItem,
    vscode.workspace.registerTextDocumentContentProvider(SCHEME, new PreviewProvider()),
    vscode.commands.registerCommand('qrvc.compile', () => openPreview('gas')),
    vscode.commands.registerCommand('qrvc.compileListing', () => openPreview('lst')),
    vscode.commands.registerCommand('qrvc.verify', cmdVerify),
    vscode.commands.registerCommand('qrvc.run', cmdRun),
    vscode.commands.registerCommand('qrvc.selectTarget', cmdSelectTarget),
    vscode.commands.registerCommand('qrvc.saveAssembly', cmdSaveAssembly),
    vscode.workspace.onDidOpenTextDocument(scheduleDiagnostics),
    vscode.workspace.onDidChangeTextDocument((e) => {
      scheduleDiagnostics(e.document);
      if (e.document.languageId === 'openqasm') {
        const key = 'preview:' + e.document.uri.toString();
        clearTimeout(debounceTimers.get(key));
        debounceTimers.set(key, setTimeout(() => refreshPreviewsFor(e.document), 600));
      }
    }),
    vscode.workspace.onDidCloseTextDocument((d) => diagnostics.delete(d.uri)),
    vscode.window.onDidChangeActiveTextEditor(updateStatus),
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (!e.affectsConfiguration('qrvc')) return;
      updateStatus();
      for (const doc of vscode.workspace.textDocuments) {
        if (doc.languageId === 'openqasm') {
          refreshDiagnostics(doc);
          refreshPreviewsFor(doc);
        }
      }
    })
  );
  for (const doc of vscode.workspace.textDocuments) scheduleDiagnostics(doc);
  updateStatus();
}

function deactivate() {
  for (const t of debounceTimers.values()) clearTimeout(t);
}

module.exports = { activate, deactivate };
