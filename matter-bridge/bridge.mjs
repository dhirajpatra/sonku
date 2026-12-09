#!/usr/bin/env node
/**
 * Sonku Matter bridge: Sonku itself appears in the Google Home app.
 *
 * Exposes an Aggregator with two bridged devices:
 *   "Sonku Speaker" (Speaker: volume 0-100 <-> Level, mute <-> pause listening)
 *   "Sonku Robot"   (On/Off plug: on = resume listening, off = pause)
 *
 * Commissioning is standard Matter: BLE when a Bluetooth adapter exists
 * (the phone app pairs over Bluetooth, then everything runs over Wi-Fi),
 * plus manual-code/IP commissioning on the LAN. Pairing codes are written to
 * pairing.json + pairing.png and served on the health endpoint for the admin panel.
 *
 * Env: SONKU_URL (default http://127.0.0.1:8000), SONKU_USER, SONKU_PASS,
 *      MATTER_PORT (default 5541), HEALTH_PORT (default 5542),
 *      PASSCODE, DISCRIMINATOR (first run only; then persisted in matter storage).
 * Flags: --storage-path <dir> (default ./matter-storage), --no-ble,
 *        --check (validate definitions + write pairing files, no networking).
 */
import { Environment, ServerNode, StorageService, VendorId } from "@matter/main";
import { BridgedDeviceBasicInformationServer } from "@matter/main/behaviors/bridged-device-basic-information";
import { OnOffPlugInUnitDevice } from "@matter/main/devices/on-off-plug-in-unit";
import { SpeakerDevice } from "@matter/main/devices/speaker";
import { AggregatorEndpoint } from "@matter/main/endpoints/aggregator";
import { Endpoint } from "@matter/main";
import { createServer } from "node:http";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { writeFile, readFile } from "node:fs/promises";
import QRCode from "qrcode";
import { SonkuLink, pctToLevel, levelToPct, groupManualCode, ensureDirectLocal } from "./sonku.mjs";
import { offlineCodes, VID, PID } from "./pairing.mjs";

ensureDirectLocal();

const HERE = dirname(fileURLToPath(import.meta.url));
const CHECK_ONLY = process.argv.includes("--check");
const env = Environment.default;

if (!env.vars.string("storage.path")) {
    env.vars.set("storage.path", join(HERE, "matter-storage"));
}

// BLE is what the phone app pairs over. The import itself can fail (no BlueZ libs),
// and starting without an adapter fails later; both fall back to IP commissioning.
let bleWanted = !process.argv.includes("--no-ble");
try {
    await import("@matter/nodejs-ble");
} catch (error) {
    console.log(`Bluetooth package unavailable (${error.message}); continuing without BLE.`);
    bleWanted = false;
}
env.vars.set("ble.enable", bleWanted);

const sonku = new SonkuLink({
    base: process.env.SONKU_URL || "http://127.0.0.1:8000",
    user: process.env.SONKU_USER || "admin",
    pass: process.env.SONKU_PASS || "",
});
const HEALTH_PORT = Number(process.env.HEALTH_PORT || 5542);
const MATTER_PORT = Number(process.env.MATTER_PORT || 5541);

async function loadConfig() {
    const manager = await env.get(StorageService).open("sonku-bridge");
    const config = manager.createContext("config");
    const get = async (key, fallback) => (await config.has(key) ? config.get(key) : fallback);
    const passcode = Number(process.env.PASSCODE || (await get("passcode", 20202021)));
    const discriminator = Number(process.env.DISCRIMINATOR || (await get("discriminator", 3840)));
    const uniqueId = process.env.UNIQUE_ID || (await get("uniqueId", `sonku-${Date.now().toString(36)}`));
    await config.set({ passcode, discriminator, uniqueId });
    await manager.close();
    return { passcode, discriminator, uniqueId };
}

function bridgedInfo(name, uniqueId) {
    return {
        nodeLabel: name,
        productName: name,
        productLabel: name,
        serialNumber: `sonku-${uniqueId}-${name.replace(/\W+/g, "-").toLowerCase()}`,
        reachable: true,
    };
}

function buildEndpoints(uniqueId, on, level) {
    const aggregator = new Endpoint(AggregatorEndpoint, { id: "aggregator" });
    const plug = new Endpoint(OnOffPlugInUnitDevice.with(BridgedDeviceBasicInformationServer), {
        id: "sonku-robot",
        bridgedDeviceBasicInformation: bridgedInfo("Sonku Robot", uniqueId),
        onOff: { onOff: on },
    });
    const speaker = new Endpoint(SpeakerDevice.with(BridgedDeviceBasicInformationServer), {
        id: "sonku-speaker",
        bridgedDeviceBasicInformation: bridgedInfo("Sonku Speaker", uniqueId),
        onOff: { onOff: on }, // speaker mute state: false = muted
        levelControl: { currentLevel: level },
    });
    return { aggregator, plug, speaker };
}

async function writePairingFiles(state) {
    await writeFile(join(HERE, "pairing.json"), JSON.stringify(state, null, 2));
    await QRCode.toFile(join(HERE, "pairing.png"), state.qr, { width: 512, margin: 2 });
}

const { passcode, discriminator, uniqueId } = await loadConfig();

if (CHECK_ONLY) {
    // No networking, no Sonku needed: validate definitions, compute codes, write files.
    const { plug, speaker } = buildEndpoints(uniqueId, true, pctToLevel(80));
    for (const [name, ev] of [
        ["plug onOff", plug.events?.onOff?.onOff$Changed],
        ["speaker onOff", speaker.events?.onOff?.onOff$Changed],
        ["speaker level", speaker.events?.levelControl?.currentLevel$Changed],
    ]) {
        if (typeof ev?.on !== "function") throw new Error(`event path missing: ${name}`);
    }
    const codes = offlineCodes({ passcode, discriminator, ble: bleWanted });
    const state = {
        manual: codes.manual,
        manualDisplay: groupManualCode(codes.manual),
        qr: codes.qr,
        commissioned: false,
        fabrics: 0,
        ble: bleWanted,
        port: MATTER_PORT,
        updated: new Date().toISOString(),
    };
    await writePairingFiles(state);
    const reach = await sonku.status();
    console.log(`Manual pairing code: ${state.manualDisplay}`);
    console.log(`QR payload: ${state.qr}`);
    console.log(`Sonku reachable: ${reach ? `yes (volume ${reach.volume}%, ${reach.paused ? "paused" : "live"})` : "no"}`);
    console.log("check ok: definitions valid, events wired, pairing files written.");
    process.exit(0);
}

const initial = await sonku.status();
if (!initial) console.log("Sonku is not reachable at startup; bridging with defaults until it answers.");
const startVolume = initial?.volume ?? 80;
const startOn = !(initial?.paused ?? false);

const server = await ServerNode.create({
    id: uniqueId,
    network: { port: MATTER_PORT },
    commissioning: { passcode, discriminator },
    productDescription: { name: "Sonku", deviceType: AggregatorEndpoint.deviceType },
    basicInformation: {
        vendorName: "Sonku",
        vendorId: VendorId(VID), // test VID: personal use, not certified (see README)
        nodeLabel: "Sonku Robot",
        productName: "Sonku Robot Bridge",
        productLabel: "Sonku Robot Bridge",
        productId: PID,
        serialNumber: `sonku-${uniqueId}`,
        uniqueId,
    },
});

const { aggregator, plug, speaker } = buildEndpoints(uniqueId, startOn, pctToLevel(startVolume));
await server.add(aggregator);
await aggregator.add(plug);
await aggregator.add(speaker);

// Echo suppression: state we set ourselves from Sonku polls must not loop back.
const quietUntil = new Map();
const markQuiet = id => quietUntil.set(id, Date.now() + 1500);
const isQuiet = id => (quietUntil.get(id) || 0) > Date.now();

plug.events.onOff.onOff$Changed.on(async on => {
    if (isQuiet("plug")) return;
    console.log(`Sonku Robot switched ${on ? "ON (resume)" : "OFF (pause)"}`);
    try {
        await sonku.setPaused(!on);
    } catch (error) {
        console.log(`Could not reach Sonku: ${error.message}`);
    }
});
speaker.events.onOff.onOff$Changed.on(async on => {
    if (isQuiet("speaker-mute")) return;
    console.log(`Sonku Speaker ${on ? "unmuted (resume)" : "muted (pause)"}`);
    try {
        await sonku.setPaused(!on);
    } catch (error) {
        console.log(`Could not reach Sonku: ${error.message}`);
    }
});
let levelTimer = null;
speaker.events.levelControl.currentLevel$Changed.on(level => {
    if (isQuiet("speaker-level")) return;
    clearTimeout(levelTimer); // transitions animate through levels; only send the landing value
    levelTimer = setTimeout(async () => {
        const pct = levelToPct(level ?? 0);
        console.log(`Sonku Speaker volume -> ${pct}%`);
        try {
            await sonku.setVolume(pct);
        } catch (error) {
            console.log(`Could not reach Sonku: ${error.message}`);
        }
    }, 400);
});

function livePairingState() {
    const comm = server.stateOf("commissioning");
    const codes = comm.pairingCodes;
    return {
        manual: codes.manualPairingCode,
        manualDisplay: groupManualCode(codes.manualPairingCode),
        qr: codes.qrPairingCode,
        commissioned: !!comm.commissioned,
        fabrics: Object.keys(comm.fabrics || {}).length,
        ble: bleWanted && env.vars.string("ble.enable") !== "false",
        port: MATTER_PORT,
        updated: new Date().toISOString(),
    };
}

try {
    await server.start();
} catch (error) {
    if (bleWanted && /ble|bleno|noble|hci|adapter|permission|eperm|eacces/i.test(String(error?.message || error))) {
        console.log(`Bluetooth unavailable (${error.message}); restarting with IP-only commissioning.`);
        env.vars.set("ble.enable", false);
        await server.start();
    } else {
        throw error;
    }
}

const pairing = livePairingState();
await writePairingFiles(pairing);
console.log(`Manual pairing code: ${pairing.manualDisplay}`);
console.log(`QR payload: ${pairing.qr}`);
console.log(`Sonku Matter bridge online (port ${MATTER_PORT}, BLE ${pairing.ble ? "on" : "off"}).`);
console.log("Phone: Google Home app -> + Add -> Matter device -> scan the QR in the Home tab.");

// Sync Sonku -> Matter state every 10 s so the Home app shows truth.
let lastSynced = { volume: startVolume, on: startOn };
async function pollSonku() {
    const st = await sonku.status();
    if (!st) return { reachable: false };
    const on = !st.paused;
    if (st.volume !== lastSynced.volume) {
        markQuiet("speaker-level");
        await speaker.set({ levelControl: { currentLevel: pctToLevel(st.volume) } });
    }
    if (on !== lastSynced.on) {
        markQuiet("plug");
        markQuiet("speaker-mute");
        await plug.set({ onOff: { onOff: on } });
        await speaker.set({ onOff: { onOff: on } });
    }
    lastSynced = { volume: st.volume, on };
    return { reachable: true, ...st };
}

createServer(async (req, res) => {
    try {
        if (req.url === "/qr.png") {
            const png = await readFile(join(HERE, "pairing.png"));
            res.writeHead(200, { "Content-Type": "image/png", "Cache-Control": "no-store" });
            res.end(png);
            return;
        }
        const live = livePairingState();
        await writePairingFiles(live);
        res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
        res.end(JSON.stringify({ running: true, ...live }));
    } catch (error) {
        res.writeHead(500, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ running: true, error: String(error?.message || error) }));
    }
}).listen(HEALTH_PORT, "127.0.0.1", () => console.log(`Health endpoint: http://127.0.0.1:${HEALTH_PORT}/`));

setInterval(() => pollSonku().catch(error => console.log(`Sonku poll failed: ${error.message}`)), 10_000);
