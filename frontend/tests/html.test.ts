import { describe, expect, it } from "vitest";
import { esc } from "../src/shared/html";

describe("esc", () => {
  it("neutralises markup and attribute breakouts", () => {
    expect(esc(`<img src=x onerror="alert(1)">'&`)).toBe("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&#39;&amp;");
  });
  it("leaves plain text alone", () => expect(esc("phone-a1 North")).toBe("phone-a1 North"));
});
