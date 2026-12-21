import { expect, test } from "vitest";
import { describe as tell, face, keepOrder, label, moveCard, sortCards } from "./cards";

test("reads every kind of card", () => {
  expect(label("10H1")).toBe("10♥");
  expect(face("QD0")).toMatchObject({ rank: "Q", red: true, name: "Q of diamonds" });
  expect(face("JS0")).toMatchObject({ joker: false, rank: "J", red: false }); // a jack is not a joker
  expect(face("JK3").joker).toBe(true);
});

test("sorts by suit or by rank, jokers last", () => {
  const hand = ["JK0", "10H0", "2H0", "2S0", "KD0"];
  expect(sortCards(hand, "suit")).toEqual(["2S0", "2H0", "10H0", "KD0", "JK0"]);
  expect(sortCards(hand, "rank")).toEqual(["2S0", "2H0", "10H0", "KD0", "JK0"]);
  expect(sortCards(["3S0", "2H0"], "rank")).toEqual(["2H0", "3S0"]);
});

test("keeps my order: played cards leave, new cards go right", () => {
  expect(keepOrder(["KD0", "2H0", "5S0"], ["2H0", "7C0", "KD0"])).toEqual(["KD0", "2H0", "7C0"]);
});

test("moves a card both ways", () => {
  expect(moveCard(["a", "b", "c"], "a", "c")).toEqual(["b", "c", "a"]);
  expect(moveCard(["a", "b", "c"], "c", "a")).toEqual(["c", "a", "b"]);
  expect(moveCard(["a", "b"], "a", "a")).toEqual(["a", "b"]);
});

test("tells what happened", () => {
  expect(tell({ seat: 2, move: "Discard", cards: ["7H0"] })).toBe("AI 2 threw 7♥");
  expect(tell({ seat: 0, move: "Discard", cards: [] })).toBe("You went out!");
  expect(tell({ seat: 1, move: "TakeJoker", cards: ["9H0", "JK0"] })).toBe("AI 1 took a joker with 9♥");
});
