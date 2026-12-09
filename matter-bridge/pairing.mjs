// Pairing-code helpers shared by the bridge (offline --check mode) and self-tests.
// The running server reads these same values from its commissioning behavior;
// this module computes them from first principles so --check needs no network.
import { ManualPairingCodeCodec, QrPairingCodeCodec } from "@matter/main/types";

export const VID = 0xfff1; // test vendor ID: personal use, not certified
export const PID = 0x8000;

export function discoveryMask(ble) {
    return (ble ? 2 : 0) | 4; // bit1 BLE, bit2 already on the IP network (the Pi is on LAN)
}

export function offlineCodes({ passcode, discriminator, vendorId = VID, productId = PID, ble = true }) {
    if (!Number.isInteger(passcode) || !Number.isInteger(discriminator)) {
        throw new Error("passcode and discriminator must be integers");
    }
    const manual = ManualPairingCodeCodec.encode({ discriminator, passcode });
    const qr = QrPairingCodeCodec.encode([
        {
            version: 0,
            vendorId,
            productId,
            flowType: 0, // Standard: commissionable on power-up
            discoveryCapabilities: discoveryMask(ble),
            discriminator,
            passcode,
        },
    ]);
    // Self-validating: decode both and compare against the inputs.
    const qrBack = QrPairingCodeCodec.decode(qr)[0];
    const manualBack = ManualPairingCodeCodec.decode(manual);
    if (qrBack.passcode !== passcode || qrBack.discriminator !== discriminator) {
        throw new Error("QR round-trip mismatch");
    }
    if (manualBack.passcode !== passcode) {
        throw new Error("manual-code round-trip mismatch");
    }
    return { manual, qr };
}
