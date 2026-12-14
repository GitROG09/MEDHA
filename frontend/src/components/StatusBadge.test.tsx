import { cleanup, render, screen } from "@testing-library/react";
import { afterEach } from "vitest";
import { describe, expect, it } from "vitest";
import { StatusBadge } from "./StatusBadge";

afterEach(cleanup);

describe("StatusBadge", () => {
  it("communicates the actual execution status accessibly", () => {
    render(<StatusBadge status="PARTIAL_FAILURE" />);
    expect(screen.getByRole("status")).toHaveTextContent("PARTIAL FAILURE");
  });

  it("does not map an unknown status to success", () => {
    render(<StatusBadge status="INTERRUPTED" />);
    expect(screen.getByRole("status")).toHaveTextContent("INTERRUPTED");
    expect(screen.getByRole("status")).not.toHaveClass("status-success");
  });
});
