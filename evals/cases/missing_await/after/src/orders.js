import { inStock } from "./stock.js";

export async function placeOrder(db, itemId, userId) {
  if (!inStock(db, itemId)) {
    throw new Error("Out of stock");
  }
  await db.run("INSERT INTO orders (item, user) VALUES (?, ?)", itemId, userId);
}
