import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("../src/shared/api", () => ({ api: { arm: vi.fn(), solve: vi.fn() } }));

describe("runCalibration", () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.resetModules(); });

  it("checks that sound can play before arming, so a blocked browser never leaves the server armed", async () => {
    class BlockedContext { state = "suspended"; sampleRate = 48000; resume() { return Promise.resolve(); } }
    vi.stubGlobal("AudioContext", BlockedContext);
    const { api } = await import("../src/shared/api");
    const { runCalibration } = await import("../src/dashboard/calibration");
    await expect(runCalibration("lfm_single")).rejects.toThrow("Browser blocked sound");
    expect(api.arm).not.toHaveBeenCalled();
  });
});
