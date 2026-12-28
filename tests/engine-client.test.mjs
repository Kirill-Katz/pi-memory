import test from 'node:test';
import assert from 'node:assert/strict';
import net from 'node:net';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import {EngineClient} from '../src/engine-client.ts';

function tempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pm-'));
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  return dir;
}

function waitFor(predicate, timeoutMs = 3000) {
  return new Promise((resolve, reject) => {
    const deadline = Date.now() + timeoutMs;
    const tick = () => {
      if (predicate()) return resolve();
      if (Date.now() > deadline) return reject(new Error('waitFor timed out'));
      setTimeout(tick, 5);
    };
    tick();
  });
}

/** Start a Unix-socket JSON-lines server for the client under test. */
async function startServer(t, onRequest) {
  const dir = tempDir(t);
  const socketPath = path.join(dir, 'e.sock');
  const sockets = new Set();
  const server = net.createServer(socket => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    socket.on('error', () => {});
    let buffer = '';
    const state = {socket, raw: '', close: () => socket.destroy()};
    socket.on('data', chunk => {
      const text = chunk.toString('utf8');
      state.raw += text;
      buffer += text;
      let index;
      while ((index = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, index);
        buffer = buffer.slice(index + 1);
        if (line.trim()) onRequest(JSON.parse(line), state);
      }
    });
  });
  t.after(
    () =>
      new Promise(resolve => {
        for (const socket of sockets) socket.destroy();
        server.close(() => resolve());
      })
  );
  await new Promise(resolve => server.listen(socketPath, resolve));
  return {dir, socketPath, server};
}

function makeClient(dir, socketPath) {
  return new EngineClient({
    memoryRoot: dir,
    dbPath: path.join(dir, 'memory.db'),
    pythonPath: '/nonexistent/python-should-not-be-needed',
    engineScript: '/nonexistent/engine.py',
    socketPath,
    daemonLog: path.join(dir, 'daemon.log')
  });
}

test('sends {id, op, ...payload} JSON lines and resolves results by id', async t => {
  const received = [];
  const {dir, socketPath} = await startServer(t, (request, state) => {
    received.push(request);
    state.socket.write(JSON.stringify({id: request.id, result: {echo: request}}) + '\n');
  });
  const client = makeClient(dir, socketPath);

  const first = await client.call('search', {query: 'hello', k: 3});
  const second = await client.call('status');
  assert.deepEqual(first, {echo: {id: 1, op: 'search', query: 'hello', k: 3}});
  assert.deepEqual(second, {echo: {id: 2, op: 'status'}});
  assert.deepEqual(received, [
    {id: 1, op: 'search', query: 'hello', k: 3},
    {id: 2, op: 'status'}
  ]);
  await client.stop();
});

test('rejects error responses, handles split/garbage lines, and times out', async t => {
  const {dir, socketPath, server} = await startServer(t, (request, state) => {
    if (request.op === 'fail') {
      state.socket.write(JSON.stringify({id: request.id, error: 'boom'}) + '\n');
    } else if (request.op === 'split') {
      const payload = JSON.stringify({id: request.id, result: {ok: true}}) + '\n';
      state.socket.write(payload.slice(0, 4));
      setTimeout(() => state.socket.write(payload.slice(4, 12)), 10);
      setTimeout(() => state.socket.write(payload.slice(12)), 20);
    } else if (request.op === 'garbage') {
      state.socket.write('not json at all\n');
      state.socket.write(JSON.stringify({id: request.id, result: {clean: true}}) + '\n');
    }
    // 'slow': intentionally no response.
  });
  const client = makeClient(dir, socketPath);

  await assert.rejects(() => client.call('fail'), /boom/);
  assert.deepEqual(await client.call('split'), {ok: true});
  assert.deepEqual(await client.call('garbage'), {clean: true});
  await assert.rejects(
    () => client.call('slow', {}, 60),
    /memory engine timeout after 60ms for op=slow/
  );

  // A timed-out request must not block or corrupt the next call.
  assert.deepEqual(await client.call('split'), {ok: true});
});

test('connection close rejects pending requests and reconnects', async t => {
  const {dir, socketPath} = await startServer(t, (request, state) => {
    if (request.op === 'drop') {
      state.socket.destroy();
      return;
    }
    state.socket.write(JSON.stringify({id: request.id, result: {op: request.op}}) + '\n');
  });
  const client = makeClient(dir, socketPath);

  assert.deepEqual(await client.call('ping'), {op: 'ping'});
  await assert.rejects(() => client.call('drop'), /memory engine connection closed/);
  assert.deepEqual(await client.call('ping'), {op: 'ping'});
  await client.stop();
});

test('stop closes the client socket without killing or signalling the daemon', async t => {
  const ops = [];
  const {dir, socketPath} = await startServer(t, (request, state) => {
    ops.push(request.op);
    state.socket.write(JSON.stringify({id: request.id, result: {ok: true}}) + '\n');
  });
  const client = makeClient(dir, socketPath);

  assert.deepEqual(await client.call('status'), {ok: true});
  await client.stop();
  assert.deepEqual(ops, ['status']);
  assert.ok(!ops.includes('quit'));
  // Same client can reconnect after stop (daemon keeps running).
  assert.deepEqual(await client.call('status'), {ok: true});
  assert.deepEqual(ops, ['status', 'status']);
  await client.stop();
});

test('multiplexes concurrent calls and resolves out-of-order responses by id', async t => {
  const pending = [];
  const {dir, socketPath} = await startServer(t, (request, state) => {
    pending.push({request, state});
    if (pending.length === 2) {
      for (const entry of pending.reverse()) {
        entry.state.socket.write(
          JSON.stringify({id: entry.request.id, result: {op: entry.request.op, id: entry.request.id}}) + '\n'
        );
      }
    }
  });
  const client = makeClient(dir, socketPath);

  const [a, b] = await Promise.all([client.call('first'), client.call('second')]);
  assert.deepEqual(a, {op: 'first', id: 1});
  assert.deepEqual(b, {op: 'second', id: 2});
  await client.stop();
});

test('auto-starts the daemon detached, passes env, and stop leaves it alive', async t => {
  const dir = tempDir(t);
  const socketPath = path.join(dir, 'auto.sock');
  const stubPath = path.join(dir, 'stub-daemon.mjs');
  const infoPath = path.join(dir, 'daemon-info.json');
  const pidPath = path.join(dir, 'daemon.pid');
  const logPath = path.join(dir, 'daemon.log');

  fs.writeFileSync(
    stubPath,
    `import net from 'node:net';
import fs from 'node:fs';
const socketPath = process.env.PI_MEMORY_SOCKET;
fs.writeFileSync(${JSON.stringify(pidPath)}, String(process.pid));
fs.writeFileSync(${JSON.stringify(infoPath)}, JSON.stringify({
  argv: process.argv.slice(2),
  dbPath: process.env.MEMORY_DB_PATH,
  socketPath
}));
const server = net.createServer(socket => {
  let buf = '';
  socket.on('data', chunk => {
    buf += chunk.toString('utf8');
    let index;
    while ((index = buf.indexOf('\\n')) >= 0) {
      const line = buf.slice(0, index);
      buf = buf.slice(index + 1);
      if (!line.trim()) continue;
      const request = JSON.parse(line);
      socket.write(JSON.stringify({
        id: request.id,
        result: {
          pid: process.pid,
          argv: process.argv.slice(2),
          dbPath: process.env.MEMORY_DB_PATH,
          socketPath: process.env.PI_MEMORY_SOCKET
        }
      }) + '\\n');
    }
  });
});
server.listen(socketPath);
process.on('SIGTERM', () => { server.close(); process.exit(0); });
`
  );

  const client = new EngineClient({
    memoryRoot: dir,
    dbPath: path.join(dir, 'memory.db'),
    pythonPath: process.execPath,
    engineScript: stubPath,
    socketPath,
    daemonLog: logPath
  });

  let daemonPid;
  try {
    const result = await client.call('status');
    daemonPid = result.pid;
    assert.equal(result.pid, Number(fs.readFileSync(pidPath, 'utf8')));
    assert.deepEqual(result.argv, ['--daemon']);
    assert.equal(result.dbPath, path.join(dir, 'memory.db'));
    assert.equal(result.socketPath, socketPath);
    const info = JSON.parse(fs.readFileSync(infoPath, 'utf8'));
    assert.deepEqual(info.argv, ['--daemon']);
    assert.equal(info.dbPath, path.join(dir, 'memory.db'));
    assert.equal(info.socketPath, socketPath);
    assert.ok(fs.existsSync(logPath));

    await client.stop();
    // Client stopped, daemon keeps running for other sessions.
    assert.doesNotThrow(() => process.kill(daemonPid, 0));
    // A fresh client attaches to the already-running daemon (same pid).
    const second = makeClient(dir, socketPath);
    assert.equal((await second.call('status')).pid, daemonPid);
    await second.stop();
  } finally {
    if (daemonPid) {
      try {
        process.kill(daemonPid, 'SIGTERM');
      } catch {}
      await waitFor(() => {
        try {
          process.kill(daemonPid, 0);
          return false;
        } catch {
          return true;
        }
      }, 3000).catch(() => {});
    }
  }
});

test('reports clear errors when python or engine script is missing', async t => {
  const dir = tempDir(t);
  const socketPath = path.join(dir, 'never.sock');
  const missingPython = new EngineClient({
    memoryRoot: dir,
    dbPath: path.join(dir, 'memory.db'),
    pythonPath: path.join(dir, 'no-python'),
    engineScript: path.join(dir, 'engine.py'),
    socketPath,
    daemonLog: path.join(dir, 'daemon.log')
  });
  await assert.rejects(() => missingPython.call('status'), /Python not found/);

  fs.writeFileSync(path.join(dir, 'engine.py'), '');
  const missingScript = new EngineClient({
    memoryRoot: dir,
    dbPath: path.join(dir, 'memory.db'),
    pythonPath: process.execPath,
    engineScript: path.join(dir, 'no-engine.py'),
    socketPath,
    daemonLog: path.join(dir, 'daemon.log')
  });
  await assert.rejects(() => missingScript.call('status'), /Engine script not found/);
});
