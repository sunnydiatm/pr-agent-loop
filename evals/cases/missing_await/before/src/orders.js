export async function placeOrder(db, itemId, userId) {
  await db.run("INSERT INTO orders (item, user) VALUES (?, ?)", itemId, userId);
}
