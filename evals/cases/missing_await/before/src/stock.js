export async function inStock(db, itemId) {
  const row = await db.get("SELECT count FROM stock WHERE id = ?", itemId);
  return row !== undefined && row.count > 0;
}
