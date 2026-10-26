// @vitest-environment node
import { once } from "node:events";
import fs from "node:fs";
import { createRequire } from "node:module";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vite-plus/test";
import type { EnvironmentHostEvent, EnvironmentHostRequestEvent } from "../src/index";

const require = createRequire(import.meta.url);
const nativeEnabled = process.env.RUNTIMED_NODE_NATIVE_INTEGRATION === "1";

/** A fake daemon that speaks just enough of the protocol to exercise the binding. */
describe.skipIf(!nativeEnabled)("native environment host registration", () => {
  let rt: typeof import("../src/index");
  let directory: string;
  let socketPath: string;
  let server: net.Server;
  let sockets: Set<net.Socket>;
  let capability: Record<string, unknown> | undefined;
  let hostSocket: net.Socket | undefined;
  let hostFrames: Array<Record<string, unknown>>;
  let handshakes: Array<Record<string, unknown>>;
  let rejectWith: string | undefined;

  function send(socket: net.Socket, frame: Record<string, unknown>) {
    const body = Buffer.from(JSON.stringify(frame));
    const prefix = Buffer.alloc(4);
    prefix.writeUInt32BE(body.length);
    socket.write(Buffer.concat([prefix, body]));
  }

  beforeEach(async () => {
    rt = require("../src/index.cjs");
    directory = fs.mkdtempSync(path.join(os.tmpdir(), "runt-envhost-"));
    socketPath =
      process.platform === "win32"
        ? `\\\\.\\pipe\\${path.basename(directory)}`
        : path.join(directory, "daemon.sock");
    sockets = new Set();
    capability = { protocol: 1 };
    hostSocket = undefined;
    hostFrames = [];
    handshakes = [];
    rejectWith = undefined;
    server = net.createServer((socket) => {
      sockets.add(socket);
      socket.on("close", () => sockets.delete(socket));
      socket.on("error", () => socket.destroy());
      let buffer = Buffer.alloc(0);
      let preamble = true;
      let channel: string | undefined;
      socket.on("data", (chunk) => {
        buffer = Buffer.concat([buffer, chunk]);
        if (preamble) {
          if (buffer.length < 5) return;
          expect([...buffer.subarray(0, 4)]).toEqual([0xc0, 0xde, 0x01, 0xac]);
          buffer = buffer.subarray(5);
          preamble = false;
        }
        while (buffer.length >= 4) {
          const length = buffer.readUInt32BE(0);
          if (buffer.length < 4 + length) return;
          const frame = JSON.parse(buffer.subarray(4, 4 + length).toString());
          buffer = buffer.subarray(4 + length);
          if (channel === undefined) {
            channel = frame.channel;
            handshakes.push(frame);
            if (channel === "environment_host" && rejectWith) {
              send(socket, {
                type: "rejected",
                reason: "another environment host is registered",
                holder: rejectWith,
              });
              socket.end();
            } else if (channel === "environment_host") {
              hostSocket = socket;
              send(socket, { type: "registered", protocol: 1 });
            }
            continue;
          }
          if (channel === "pool" && frame.type === "get_daemon_info") {
            send(socket, {
              type: "daemon_info",
              protocol_version: 4,
              daemon_api_version: 3,
              daemon_version: "0.5.6+fixture",
              pid: 42,
              started_at: "2026-09-29T00:00:00Z",
              ...(capability ? { environment_host: capability } : {}),
            });
          } else if (channel === "environment_host") {
            hostFrames.push(frame);
          }
        }
      });
    });
    server.listen(socketPath);
    await once(server, "listening");
  });

  afterEach(async () => {
    for (const socket of sockets) socket.destroy();
    await new Promise<void>((resolve, reject) =>
      server.close((error) => (error ? reject(error) : resolve())),
    );
    fs.rmSync(directory, { recursive: true, force: true });
  });

  it("returns null when the daemon does not advertise the capability", async () => {
    capability = undefined;
    await expect(
      rt.openEnvironmentHostRegistration({
        socketPath,
        hostId: "test-host",
        builderId: "test-builder",
      }),
    ).resolves.toBeNull();
    expect(handshakes.map((h) => h.channel)).toEqual(["pool"]);
  });

  it("rejects invalid ids before connecting", async () => {
    await expect(
      rt.openEnvironmentHostRegistration({
        socketPath,
        hostId: "Bad Host",
        builderId: "test-builder",
      }),
    ).rejects.toThrow("invalid host_id");
    await expect(
      rt.openEnvironmentHostRegistration({
        socketPath,
        hostId: "test-host",
        builderId: "",
      }),
    ).rejects.toThrow("invalid builder id");
    expect(handshakes).toEqual([]);
  });

  it("registers with its builder and round-trips a request", async () => {
    const registration = await rt.openEnvironmentHostRegistration({
      socketPath,
      hostId: "test-host",
      builderId: "test-builder",
      builderVersion: "1.2.3",
    });
    if (!registration) throw new Error("registration unsupported");
    try {
      expect(handshakes.at(-1)).toEqual({
        channel: "environment_host",
        host_id: "test-host",
        builder: { id: "test-builder", version: "1.2.3" },
      });
      await vi.waitFor(() => expect(hostSocket).toBeDefined());
      send(hostSocket!, {
        type: "request",
        id: "r1",
        op: "create",
        purpose: "inline",
        prefix: "/tmp/env",
        specs: ["ipykernel", "pandas"],
        channels: [],
        default_python: ">=3.13",
      });
      const raw = await registration.nextEvent();
      const event = JSON.parse(raw!) as EnvironmentHostEvent;
      expect(event.type).toBe("request");
      const request = event as EnvironmentHostRequestEvent;
      expect(request.specs).toEqual(["ipykernel", "pandas"]);
      expect(request.default_python).toBe(">=3.13");

      registration.progress("r1", JSON.stringify({ phase: "solving", spec_count: 2 }));
      registration.respondError(
        "r1",
        JSON.stringify({
          kind: "policy_blocked",
          message: "pandas is blocked",
          items: [{ label: "pandas", detail: "blocked by policy" }],
        }),
      );
      await vi.waitFor(() => expect(hostFrames.length).toBeGreaterThanOrEqual(2));
      expect(hostFrames[0]).toEqual({
        type: "progress",
        id: "r1",
        phase: { phase: "solving", spec_count: 2 },
      });
      expect(hostFrames[1]).toMatchObject({
        type: "response",
        id: "r1",
        ok: false,
        error: { kind: "policy_blocked", message: "pandas is blocked" },
      });
      expect(() => registration.respondError("r1", "not json")).toThrow("invalid error JSON");

      registration.respondOk("r2", ["defaults"]);
      await vi.waitFor(() => expect(hostFrames.length).toBeGreaterThanOrEqual(3));
      expect(hostFrames[2]).toEqual({
        type: "response",
        id: "r2",
        ok: true,
        channels_used: ["defaults"],
      });
    } finally {
      registration.close();
    }
    await vi.waitFor(() => expect(hostFrames.at(-1)).toEqual({ type: "close" }));
  });

  it("surfaces a rejected registration with the holder", async () => {
    rejectWith = "other-host";
    await expect(
      rt.openEnvironmentHostRegistration({
        socketPath,
        hostId: "test-host",
        builderId: "test-builder",
      }),
    ).rejects.toThrow("other-host");
  });
});
