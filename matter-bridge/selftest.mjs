// Unit tests for the bridge helpers. Run: npm test (node --test selftest.mjs)
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { SonkuLink, pctToLevel, levelToPct, groupManualCode, ensureDirectLocal } from "./sonku.mjs";
import { offlineCodes, discoveryMask } from "./pairing.mjs";

ensureDirectLocal();

describe("volume mapping", () => {
    it("maps percent to Matter level 1-254 and back", () => {
        assert.equal(pctToLevel(0), 1); // Matter forbids level 0
        assert.equal(pctToLevel(100), 254);
        assert.equal(pctToLevel(50), 127);
        assert.equal(levelToPct(254), 100);
        assert.equal(levelToPct(127), 50);
        for (const pct of [0, 1, 33, 80, 100]) {
            assert.ok(Math.abs(levelToPct(pctToLevel(pct)) - pct) <= 1, `round-trip ${pct}`);
        }
    });
    it("groups manual codes for display", () => {
        assert.equal(groupManualCode("34970112332"), "3497-011-2332");
        assert.equal(groupManualCode("bogus"), "bogus");
    });
});

describe("offline pairing codes", () => {
    it("is deterministic and self-validated", () => {
        const a = offlineCodes({ passcode: 20202021, discriminator: 3840, ble: true });
        const b = offlineCodes({ passcode: 20202021, discriminator: 3840, ble: true });
        assert.deepEqual(a, b);
        assert.match(a.qr, /^MT:/);
        assert.match(a.manual, /^\d{11}$/);
        const noBle = offlineCodes({ passcode: 20202021, discriminator: 3840, ble: false });
        assert.notEqual(noBle.qr, a.qr); // discovery capabilities differ
    });
    it("rejects bad inputs", () => {
        assert.throws(() => offlineCodes({ passcode: "x", discriminator: 3840 }));
        assert.throws(() => offlineCodes({ passcode: 20202021, discriminator: 99999 })); // > 12 bits
    });
    it("computes discovery masks", () => {
        assert.equal(discoveryMask(true), 6); // BLE + on IP network
        assert.equal(discoveryMask(false), 4); // IP network only
    });
});

describe("SonkuLink", () => {
    function stub(handler) {
        const server = createServer(handler);
        return new Promise(resolve => {
            server.listen(0, "127.0.0.1", () => resolve({ server, port: server.address().port }));
        });
    }

    it("reads volume/paused from /api/status with auth + CSRF header", async () => {
        let seen;
        const { server, port } = await stub((req, res) => {
            seen = req.headers;
            res.writeHead(200, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ audio: { volume: 60 }, robot: { paused: true } }));
        });
        try {
            const link = new SonkuLink({ base: `http://127.0.0.1:${port}`, user: "admin", pass: "pw" });
            assert.deepEqual(await link.status(), { volume: 60, paused: true });
            assert.equal(seen.authorization, "Basic " + Buffer.from("admin:pw").toString("base64"));
        } finally {
            server.close();
        }
    });

    it("posts volume and pause/resume with the CSRF header", async () => {
        const calls = [];
        const { server, port } = await stub((req, res) => {
            let body = "";
            req.on("data", c => (body += c));
            req.on("end", () => {
                calls.push({ method: req.method, url: req.url, csrf: req.headers["x-sonku"], body });
                res.writeHead(200, { "Content-Type": "application/json" });
                res.end("{}");
            });
        });
        try {
            const link = new SonkuLink({ base: `http://127.0.0.1:${port}` });
            await link.setVolume(42);
            await link.setPaused(true);
            await link.setPaused(false);
            assert.deepEqual(
                calls.map(c => [c.method, c.url, c.body]),
                [
                    ["POST", "/api/audio/volume", JSON.stringify({ volume: 42 })],
                    ["POST", "/api/control/pause", ""],
                    ["POST", "/api/control/resume", ""],
                ],
            );
            assert.ok(calls.every(c => c.csrf === "1"));
        } finally {
            server.close();
        }
    });

    it("status() returns null when Sonku is down", async () => {
        const link = new SonkuLink({ base: "http://127.0.0.1:1" }); // nothing listens here
        assert.equal(await link.status(), null);
    });
});
