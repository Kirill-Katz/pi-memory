import {spawn} from 'node:child_process';
import {closeSync, existsSync, mkdirSync, openSync} from 'node:fs';
import net from 'node:net';

export interface EngineClientOptions {
  memoryRoot: string;
  dbPath: string;
  pythonPath: string;
  engineScript: string;
  socketPath: string;
  daemonLog: string;
}

interface PendingRequest {
  resolve: (value: any) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * JSON-lines client for the shared memory engine daemon (engine/memory_engine.py
 * --daemon). Connects to a Unix domain socket; starts the daemon detached on
 * first use and reconnects if the connection drops.
 */
export class EngineClient {
  private readonly options: EngineClientOptions;
  private sock: net.Socket | null = null;
  private connecting: Promise<net.Socket> | null = null;
  private buffer = '';
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();
  private lastError = '';

  constructor(options: EngineClientOptions) {
    this.options = options;
  }

  private attach(socket: net.Socket): net.Socket {
    this.sock = socket;
    this.buffer = '';
    socket.removeAllListeners('error');
    socket.setEncoding('utf8');
    socket.on('data', (chunk: string) => {
      this.buffer += chunk;
      let index: number;
      while ((index = this.buffer.indexOf('\n')) >= 0) {
        const line = this.buffer.slice(0, index).trim();
        this.buffer = this.buffer.slice(index + 1);
        if (!line) continue;
        let message: any;
        try {
          message = JSON.parse(line);
        } catch {
          continue;
        }
        const request = this.pending.get(message.id);
        if (!request) continue;
        this.pending.delete(message.id);
        clearTimeout(request.timer);
        if (message.error) request.reject(new Error(message.error));
        else request.resolve(message.result);
      }
    });
    socket.on('error', error => this.handleClose(socket, error));
    socket.on('close', () => this.handleClose(socket));
    return socket;
  }

  private handleClose(socket: net.Socket, error?: Error): void {
    if (this.sock !== socket) return;
    this.sock = null;
    if (error) this.lastError = error.message;
    this.failAll(new Error(`memory engine connection closed${error ? `: ${error.message}` : ''}`));
  }

  private failAll(error: Error): void {
    for (const request of this.pending.values()) {
      clearTimeout(request.timer);
      request.reject(error);
    }
    this.pending.clear();
  }

  private tryConnect(timeoutMs: number): Promise<net.Socket | null> {
    return new Promise(resolve => {
      const socket = net.createConnection(this.options.socketPath);
      let settled = false;
      const finish = (ok: boolean) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (ok) {
          resolve(this.attach(socket));
        } else {
          socket.destroy();
          resolve(null);
        }
      };
      const timer = setTimeout(() => finish(false), timeoutMs);
      socket.once('connect', () => finish(true));
      socket.once('error', (error: Error) => {
        this.lastError = error.message;
        finish(false);
      });
    });
  }

  private startDaemon(): void {
    const {pythonPath, engineScript, memoryRoot, dbPath, socketPath, daemonLog} = this.options;
    if (!existsSync(pythonPath)) {
      throw new Error(`Python not found at ${pythonPath}. Run scripts/setup-engine.sh to install the engine venv.`);
    }
    if (!existsSync(engineScript)) {
      throw new Error(`Engine script not found at ${engineScript}`);
    }
    mkdirSync(memoryRoot, {recursive: true});
    const logFd = openSync(daemonLog, 'a');
    try {
      const child = spawn(pythonPath, [engineScript, '--daemon'], {
        env: {...process.env, MEMORY_DB_PATH: dbPath, PI_MEMORY_SOCKET: socketPath},
        detached: true,
        stdio: ['ignore', logFd, logFd]
      });
      child.unref();
    } finally {
      closeSync(logFd);
    }
  }

  private async connectOrStart(): Promise<net.Socket> {
    const existing = await this.tryConnect(300);
    if (existing) return existing;
    this.startDaemon();
    const deadline = Date.now() + 30000;
    while (Date.now() < deadline) {
      const socket = await this.tryConnect(500);
      if (socket) return socket;
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    throw new Error(
      `memory engine daemon did not start (${this.options.socketPath}): ${this.lastError || 'timeout'}. See ${this.options.daemonLog}`
    );
  }

  private ensureSocket(): Promise<net.Socket> {
    if (this.sock && !this.sock.destroyed) return Promise.resolve(this.sock);
    if (!this.connecting) {
      this.connecting = this.connectOrStart().finally(() => {
        this.connecting = null;
      });
    }
    return this.connecting;
  }

  async call<T = any>(op: string, payload: Record<string, unknown> = {}, timeoutMs = 180000): Promise<T> {
    const socket = await this.ensureSocket();
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`memory engine timeout after ${timeoutMs}ms for op=${op}`));
      }, timeoutMs);
      this.pending.set(id, {resolve, reject, timer});
      socket.write(`${JSON.stringify({id, op, ...payload})}\n`, error => {
        if (!error) return;
        const request = this.pending.get(id);
        if (request) {
          this.pending.delete(id);
          clearTimeout(request.timer);
          request.reject(error);
        }
      });
    });
  }

  async stop(): Promise<void> {
    const socket = this.sock;
    this.sock = null;
    if (!socket || socket.destroyed) return;
    socket.end();
  }
}
