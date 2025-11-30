# Product Specifications — E-Shop Checkout

## Summary
This document specifies business rules and expected behaviors for the E-Shop Checkout page.

## Pricing & Items
- Item SKUs:
  - `A1` — Item A — Price: $25.00
  - `B2` — Item B — Price: $15.00
  - `C3` — Item C — Price: $8.00

## Discount Codes
- `SAVE15` applies a **15% discount** to the subtotal (before shipping).
- Only one coupon may be applied at a time.
- Invalid or unknown coupons must result in an explicit error message to the user.

## Shipping Rules
- **Standard** shipping: $0.00
- **Express** shipping: $10.00
- Shipping cost is added after discounts.

## Payment & Checkout
- Payment methods supported: `Credit Card`, `PayPal`.
- If form validation passes and payment flow completes, the UI must display **"Payment Successful!"**.
- The `Pay Now` button is disabled until required fields are filled (frontend validation).

## Validation Rules
- Name, Email, and Address are required.
- Email must be a syntactically valid email address.
- Quantities are integers ≥ 0. If quantity is set to 0 the item is removed from cart.
- Subtotal = sum(item_price × quantity). Discount = 15% if `SAVE15` applied.
- Total = max(0, subtotal - discount + shipping).

## Examples
- Example: Cart contains A1 (1) and B2 (2):
  - Subtotal = 25 + (15×2) = 55.00
  - Applying `SAVE15` discount = 8.25
  - Choosing Express shipping adds 10.00
  - Total = 55.00 - 8.25 + 10.00 = 56.75

## Grounding note
All automated tests must reference this document as the definitive source for business rule expectations.
